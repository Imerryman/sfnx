// The bookkeeping of batched windows in flight across pipeline stages (ds41 WP5; pipe.hpp, Engine::launch_rows, finish,
// commit_rows): plain C++, so tools/pipe_sched_test.cpp runs it on the CPU against a model of the stages' queues.
//
// A regular ticket is a launched window: its lanes (no lane is in two windows until the first is committed: a lane's next
// window reads what its commit leaves), its slot (the cards' buffers its outputs stay in until its commit: the rows'
// snapshots a commit cuts back to, the head's logits and read for the sampler and the draft layer), and how many of its
// stages' parts are enqueued. A stage's cards take the windows' parts in ticket order. Stage 0's part is enqueued at
// launch; a later stage's only when something needs the window's results (finish) or every card idle (a drain, before
// a ring clear): so work the host puts on a later stage between two windows (the draft layer's calls for the window
// just finished, its commit's copies) runs before the next window's part there, while the stage before is already busy
// with that next window. The order of a ticket's due parts: stage by stage, each stage's parts in ticket order.
//
// One lane alone leaves the first stage idle while its window runs on the later ones. launch_behind starts the lane's next
// window there on a guess (Engine::ahead): that every row of the window before it stands, and what follows them. It is no
// window yet: nothing of it goes to a later stage, in a drain either. keep() makes it one, once the window before it stood
// whole; drop() lets it go, and its slot is the last taken again (its first stage may still be running it)
#pragma once

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fnx {

class PipeSched {
public:
    struct Ticket {
        unsigned id = 0;
        int slot = -1;
        std::vector<int> lanes;
        int parts = 0;          // its stages' parts enqueued: stages 0 .. parts - 1
        bool finished = false;  // its results read (every part enqueued and done)
        unsigned on = 0;        // launch_behind: the window it is a guess behind, until keep()
    };
    using Part = std::pair<unsigned, int>;   // (ticket, stage)

    PipeSched(int stages, int slots) : stages_(stages), slots_(slots), used_((size_t) (slots > 0 ? slots : 0), false) {
        if (stages < 1 || slots < 1) throw std::logic_error("pipe sched: a stage and a slot at least");
    }
    int stages() const { return stages_; }
    int slots() const { return slots_; }
    int in_flight() const { return (int) t_.size(); }
    bool lane_busy(int lane) const {
        for (const Ticket& t : t_)
            for (int l : t.lanes)
                if (l == lane) return true;
        return false;
    }
    // the slot a launch over these lanes would take, or throws (changing nothing): a lane twice, a lane in a window in
    // flight, or every slot taken
    int next_slot(const std::vector<int>& lanes) const {
        for (size_t i = 0; i < lanes.size(); ++i) {
            for (size_t j = 0; j < i; ++j)
                if (lanes[j] == lanes[i]) throw std::runtime_error("launch_rows: a lane twice in one window");
            if (lane_busy(lanes[i]))
                throw std::runtime_error("launch_rows: lane " + std::to_string(lanes[i]) + " is in a window in flight (finish and commit it first)");
        }
        return free_slot();
    }
    unsigned last() const { return next_; }   // the ticket given out last (0: none yet)
    // a new window over lanes, its stage 0 part enqueued by the caller now: its ticket (next_slot's slot)
    unsigned launch(const std::vector<int>& lanes) { return add(next_slot(lanes), lanes, 0); }
    // the slot launch_behind(on) would take, or throws: `on` finished or itself a guess, a guess behind it already, no slot
    int slot_behind(unsigned on) const {
        const Ticket& w = get(on);
        if (w.finished || w.on || behind(on))
            throw std::runtime_error("pipe: a guess behind ticket " + std::to_string(on) + ", which is " +
                                     (w.finished ? "finished" : w.on ? "a guess itself" : "followed by one already"));
        return free_slot();
    }
    unsigned launch_behind(unsigned on) {
        const int slot = slot_behind(on);
        const std::vector<int> lanes = get(on).lanes;
        return add(slot, lanes, on);
    }
    unsigned behind(unsigned on) const {   // the guess behind ticket on, 0: none
        for (const Ticket& t : t_)
            if (on && t.on == on) return t.id;
        return 0;
    }
    void keep(unsigned id) {
        Ticket& t = at(id);
        if (!t.on || !get(t.on).finished) throw std::runtime_error("pipe: ticket " + std::to_string(id) + " kept before the window it is behind finished");
        t.on = 0;
    }
    void drop(unsigned id) {
        const Ticket& t = get(id);
        if (!t.on) throw std::runtime_error("pipe: ticket " + std::to_string(id) + " dropped, and it is no guess");
        dropped_ = t.slot;
        remove(id);
    }
#if FNX_DS41
    // Private Engine prompt path only. The usual next_slot and launch
    // continue to reject repeated lanes. This explicit successor requires
    // exactly one older ticket, already submitted in full on both stages.
    int prompt_slot(unsigned previous, int lane) const {
        if (!previous || lane < 0 || stages_ != 2 || t_.size() != 1 || t_[0].id != previous ||
            t_[0].parts != stages_ || t_[0].finished || t_[0].lanes.size() != 1 || t_[0].lanes.front() != lane)
            throw std::runtime_error("pipe: invalid full prompt predecessor");
        for (int k = 0; k < slots_; ++k)
            if (!used_[(size_t) k]) return k;
        throw std::runtime_error("pipe: missing prompt slot");
    }
    unsigned prompt_successor(unsigned previous, int lane) {
        const int slot = prompt_slot(previous, lane);
        t_.push_back(Ticket{++next_, slot, {lane}, 1, false});
        used_[(size_t) slot] = true;
        return next_;
    }
#endif
    const Ticket& get(unsigned id) const {
        for (const Ticket& t : t_)
            if (t.id == id) return t;
        throw std::runtime_error("pipe: no window in flight has ticket " + std::to_string(id));
    }
    // the parts the caller enqueues (in this order) before ticket id's results are complete: every later stage's part
    // of every ticket up to id not yet enqueued, stage by stage, each stage's in ticket order. Marked enqueued
    std::vector<Part> due(unsigned id) {
        (void) get(id);
        std::vector<Part> v;
        for (int s = 1; s < stages_; ++s)
            for (Ticket& t : t_)   // t_ holds tickets in id order
                if (t.id <= id && t.parts == s && !t.on) {
                    v.push_back({t.id, s});
                    t.parts = s + 1;
                }
        return v;
    }
    // the same for the oldest window that isn't finished: once the later stages have what follows the one before it (its commit's copies, its
    // lanes' drafts), nothing keeps this one from them, and the caller need not wait until it wants the results
    std::vector<Part> next() {
        for (const Ticket& t : t_)
            if (!t.finished) return due(t.id);
        return {};
    }
    // every part not yet enqueued, of every ticket (before a ring clear: every card must go idle)
    std::vector<Part> drain() { return t_.empty() ? std::vector<Part>{} : due(t_.back().id); }
    // its results read: every part enqueued (due) and done
    void finished(unsigned id) {
        Ticket& t = at(id);
        if (t.on) throw std::logic_error("pipe: ticket " + std::to_string(id) + " finished, and it is only a guess");
        if (t.parts != stages_) throw std::logic_error("pipe: ticket " + std::to_string(id) + " finished with stages left to enqueue");
        if (t.finished) throw std::runtime_error("finish: ticket " + std::to_string(id) + " is finished already");
        t.finished = true;
    }
    // its commit: its lanes and slot free again
    void committed(unsigned id) {
        if (!get(id).finished) throw std::runtime_error("commit_rows: ticket " + std::to_string(id) + " is not finished");
        if (behind(id)) throw std::logic_error("pipe: ticket " + std::to_string(id) + " committed with a guess behind it neither kept nor dropped");
        remove(id);
    }
    const std::vector<Ticket>& tickets() const { return t_; }

private:
    int stages_, slots_;
    std::vector<bool> used_;
    std::vector<Ticket> t_;
    unsigned next_ = 0;
    int dropped_ = -1;   // the slot of the guess dropped last, until another window takes it
    int free_slot() const {
        for (int k = 0; k < slots_; ++k)
            if (!used_[(size_t) k] && k != dropped_) return k;
        if (dropped_ >= 0 && !used_[(size_t) dropped_]) return dropped_;
        throw std::runtime_error("launch_rows: " + std::to_string(slots_) + " windows in flight already (FNX_STAGE_SLOTS)");
    }
    unsigned add(int slot, const std::vector<int>& lanes, unsigned on) {
        Ticket t;
        t.slot = slot;
        t.id = ++next_;
        t.lanes = lanes;
        t.parts = 1;
        t.on = on;
        used_[(size_t) slot] = true;
        if (slot == dropped_) dropped_ = -1;
        t_.push_back(t);
        return t.id;
    }
    void remove(unsigned id) {
        for (size_t i = 0; i < t_.size(); ++i)
            if (t_[i].id == id) {
                used_[(size_t) t_[i].slot] = false;
                t_.erase(t_.begin() + (long) i);
                return;
            }
    }
    Ticket& at(unsigned id) {
        for (Ticket& t : t_)
            if (t.id == id) return t;
        throw std::runtime_error("pipe: no window in flight has ticket " + std::to_string(id));
    }
};

}  // namespace fnx
