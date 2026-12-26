"""Compare the deployed Q2 engine, then prove image drafts on the same candidate load."""
import hashlib
import sys
from time import monotonic

import engine as prior
import run as gate

from front.server import load_tokenizer

OLD = "join8b-lanes10-vision"
NEW = "join8c-vision-gate3"
A_BUDGET = 430
TOTAL = 695  # Leaves at least 265 seconds for B before the shutdown allowance.
NAMES = ("edits", "intervals", "rate-limiter", "toposort", "ttl-cache")
BATCH_TOKENS = 64


def scoring_prompts():
    base = gate.ROOT / "proof/fixtures"
    for name in NAMES:
        prompt, distribution = prior.reference(base / f"{name}.lgr")
        gate.require(len(distribution) >= 16, f"{name}: not enough forced reference IDs")
        yield name, prompt, [row[0] for row in distribution[:16]], 8
    prefix, _ = prior.agent(base / "long-agent.bin")
    yield "agent-8192", prefix[:8192], prefix[8192:8200], 16


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def scores(engine, out, prompts):
    engine.control("PROOFPLAN")
    plan = (out / "placement.txt").read_bytes()
    gate.require(len(plan.splitlines()) == 48, "incomplete expert placement report")
    scored = {}
    for name, prompt, force, greedy in prompts:
        ids = ",".join(map(str, [*prompt, *force]))
        engine.send(f"SCORE {name} {len(force)} {greedy} {ids}")
        _, line = engine.receive(monotonic() + 20)
        tag, returned, count, tokens = line.split()
        want = len(force) + greedy
        gate.require((tag, returned, int(count)) == ("SCORED", name, want), line)
        logits = out / f"{name}.f32"
        result_ids = list(map(int, tokens.split(",")))
        gate.require(len(result_ids) == greedy and logits.stat().st_size == want * 129280 * 4,
                     f"{name}: incomplete logits or greedy continuation")
        scored[name] = (result_ids, digest(logits))
    return plan, scored


def served_text(engine, prompts):
    active = {i: gate.Reply() for i in range(len(prompts))}
    for lane, ids in enumerate(prompts):
        engine.send(f"BGEN {lane} {BATCH_TOKENS} number={lane+1} temperature=0 seed=1 ckpt=0 "
                    + ",".join(map(str, ids)))
    gate.collect_batch(engine, active, BATCH_TOKENS, monotonic() + 35)
    return [reply.ids for reply in active.values()]


def arm(engine, name, out, prompts, batch):
    gate.report(f"PASS A/{name} loaded in {gate.ready(engine):.1f}s")
    plan, scored = scores(engine, out, prompts)
    served = served_text(engine, batch)
    engine.control("PROOFPLAN")
    gate.require((out / "placement.txt").read_bytes() == plan, f"{name}: placement changed")
    return plan, scored, served


def main():
    started = monotonic()
    gate.DEADLINE = started + A_BUDGET
    env, args, cards = gate.settings("0")
    fixed = env.get("FNX_BATCH_FIXED", "-1")
    env["FNX_BATCH_FIXED"] = "0"   # A's text panel has an anchor per lane, independent of timing forecasts.
    executable = gate.ROOT / "bin"
    proof = gate.ROOT / "proof"
    gate.require(digest(executable / "sfnx-running-proof") == (proof / "running-proof.sha256").read_text().strip(),
                 "reference proof checksum differs")
    old_out, new_out = (gate.OUT / arm for arm in ("running", "candidate"))
    old_out.mkdir(exist_ok=True)
    new_out.mkdir(exist_ok=True)
    prompts = list(scoring_prompts())
    tok = load_tokenizer(gate.ROOT / "data/tokenizer-ds41")
    batch = [gate.prompt(f"Start with {mark}. {gate.LONG_REPLY}") for mark in gate.MARKERS[:4]]
    cases = gate.fixtures(tok)
    with gate.process("running", [str(executable / "sfnx-running-proof"), *args],
                      {**env, "SFNX_PROOF_DIR": str(old_out)}) as running:
        old_plan, old_scores, old_served = arm(running, "running", old_out, prompts, batch)
    gate.validate_log("running.stderr")
    with gate.process("candidate", [str(executable / "sfnx-vision-draft-proof"), *args],
                      {**env, "SFNX_PROOF_DIR": str(new_out)}) as candidate:
        new_plan, new_scores, new_served = arm(candidate, "candidate", new_out, prompts, batch)
        gate.require(new_plan == old_plan, "A: expert widths or resident expert IDs differ")
        different = [name for name in old_scores if old_scores[name] != new_scores[name]]
        gate.require(not different, "A: F32 logits or greedy IDs differ in " + ", ".join(different))
        gate.require(new_served == old_served, "A: served greedy IDs differ in the four-lane text panel")
        gate.validate_log("candidate.stderr", startup=False)
        candidate.control(f"VDFIXED {fixed}")
        gate.require(monotonic() <= gate.DEADLINE, f"A exceeded its {A_BUDGET}s limit")
        (gate.OUT / "join8c-A-passed").touch()
        gate.report(f"VERDICT A PASS matched widths and residency, six exact F32 scores, four served greedy replies "
                    f"({monotonic()-started:.1f}s)")
        gate.DEADLINE = started + TOTAL
        def off_passed():
            gate.validate_log("candidate.stderr", startup=False)
            (gate.OUT / "join8c-off-passed").touch()
            gate.report("VERDICT B OFF PASS solo and mixed pictures with drafts off")

        with gate.process("worker", gate.worker_command(), {**env, "CUDA_VISIBLE_DEVICES": cards[2]}) as worker:
            gate.drafts(candidate, worker, tok, cases, off_passed=off_passed)
    gate.validate_log("candidate.stderr", startup=False)


def verdict():
    try:
        main()
    except gate.OpenTextControl as error:
        gate.report(f"VERDICT B OPEN {error}")
        gate.report("VERDICT B ON SKIP")
        gate.report(f"SERVE {NEW} FNX_DS41_VISION_DRAFTS=0")
        return 2
    except Exception as error:
        if not (gate.OUT / "join8c-A-passed").is_file():
            gate.report(f"VERDICT A FAIL {error}")
            gate.report("VERDICT B SKIP")
            gate.report(f"SERVE {OLD}")
        elif not (gate.OUT / "join8c-off-passed").is_file():
            gate.report(f"VERDICT B OFF FAIL {error}")
            gate.report("VERDICT B ON SKIP")
            gate.report(f"SERVE {OLD}")
        else:
            gate.report(f"VERDICT B FAIL {error}")
            gate.report(f"SERVE {NEW} FNX_DS41_VISION_DRAFTS=0")
        return 1
    gate.report("VERDICT B PASS")
    gate.report(f"SERVE {NEW} FNX_DS41_VISION_DRAFTS=1")
    return 0


if __name__ == "__main__":
    sys.exit(verdict())
