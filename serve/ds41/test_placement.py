"""placement.py: what it makes, what it refuses, and that the engine's own code ranks and loads its file as it says. No card, no model."""
import array
import contextlib
import io
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement as P

ROOT = Path(__file__).resolve().parents[2]
ENGINE = r"""
#include "ds41_model.hpp"
#include "expert_tier.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
namespace fnx::ds41 {
%s
}
int main(int, char** argv) try {
    using namespace fnx::ds41;
    const std::string dir = FNX_DIR "/data/ds41-layout/";
    const auto main = fnx::read_layout(dir + "unsloth-UD-Q4_K_XL.txt"), engram = fnx::read_layout(dir + "maya-engram-Q6_K.txt");
    std::vector<Card> eight;
    if (FNX_NCARD == 8) for (int c = 0; c < 8; ++c) eight.push_back({c, c / 4, size_t(c %% 4 < 2 ? 32 : 16) << 30});
    const auto p = plan(main, &engram, nullptr, stages_for(FNX_NCARD, std::atoi(argv[1])), eight);
    const auto rank = pool_rank(p);
    const auto load = load_plan(p, main, 4096, 6, rank);
    std::printf("room %%d %%d\n", int(load.model.stages[0].resident), int(load.model.stages[1].resident));
    for (const auto& e : rank) std::printf("rank %%d\n", e.layer * NEXP + e.expert);
    for (int l = 0; l < NL; ++l) for (int e = 0; e < NEXP; ++e) if (load.resident[l][e]) std::printf("held %%d\n", l * NEXP + e);
} catch (const std::exception& e) {
    std::fprintf(stderr, "%%s\n", e.what());
    return 1;
}
"""


def windows(n, seed, like=None):
    """decode windows as lists of (expert, rows), 1 to 5 rows, six picks a row in every layer"""
    r, out = random.Random(seed), []
    for _ in range(n):
        rows, picks = r.randint(1, 5), {}
        for l in range(P.NL):
            for _ in range(rows):
                for e in r.sample(range(like or P.NE), 6): picks[l * P.NE + e] = picks.get(l * P.NE + e, 0) + 1
        out.append((rows, picks))
    return out


def text(ws, ahead=0):
    """the log of these windows; ahead: so many layers of the next one are done as a window settles, and stand in its line"""
    out = []
    for i, (rows, picks) in enumerate(ws):
        line = {g: c for g, c in picks.items() if not i or g // P.NE >= ahead}
        if i + 1 < len(ws):
            for g, c in ws[i + 1][1].items():
                if g // P.NE < ahead: line[g] = line.get(g, 0) + c
        out.append(f"V {rows} " + " ".join(f"{g}:{c}" for g, c in sorted(line.items())) + "\n")
    return "".join(out)


def reads(ws, pos=1000, skip=()):
    out = b""
    for i, (rows, picks) in enumerate(ws):
        for l in range(P.NL):
            if l in skip: continue
            flat = [g % P.NE for g, c in picks.items() if g // P.NE == l for _ in range(c)]
            out += struct.pack("<4i48x", 0x4b434950, l, pos + 100 * i, rows) + array.array("H", flat).tobytes()
    return out


class Placement(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)
        self.out = self.d / "out.bin"

    def file(self, name, content):
        path = self.d / name
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        return path

    def run_tool(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as said: P.main([str(a) for a in args])
        return said.getvalue()

    def refused(self, why, *args):
        before = sorted(os.listdir(self.d))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as e: P.main([str(a) for a in args or (self.out, f"{self.d}/{why[1]}=1")])
        self.assertIn(why[0], str(e.exception))
        self.assertEqual(sorted(os.listdir(self.d)), before, "something was written")

    # ---- what it makes
    def test_scores(self):
        """shares, not lengths; the power mean of them; a layer's counts are its scores but for the first expert's, and add up to UNIT"""
        short, long = windows(3, 1), windows(60, 2)
        self.file("a.txt", text(short)), self.file("b.txt", text(long))
        for power in (1, .25):
            self.run_tool(self.out, "--power", power, f"{self.d}/a.txt=3", f"{self.d}/b.txt=1")
            got = P.read_placement(self.out)
            for l in (0, 17, 39):
                a, b = ([sum(p.get(l * P.NE + e, 0) for _, p in ws) / (6 * sum(r for r, _ in ws)) for e in range(P.NE)] for ws in (short, long))
                want = [(.75 * x ** power + .25 * y ** power) ** (1 / power) for x, y in zip(a, b)]
                here = [c / P.UNIT for c in got[l * P.NE:(l + 1) * P.NE]]
                first = want.index(max(want))
                self.assertLess(max(abs(here[e] - want[e]) for e in range(P.NE) if e != first), 1e-9)
                self.assertEqual(sum(got[l * P.NE:(l + 1) * P.NE]), P.UNIT)
                if power == 1: self.assertAlmostEqual(here[first], want[first], delta=1e-6)   # (what rounding leaves)
                else: self.assertGreater(here[first], want[first] + 0.01)

    def test_breadth(self):
        """what two kinds of text use a little comes before what one of them uses twice as much; the average does not see it"""
        flat = [1] * (P.NL * P.NE)
        one, two = flat.copy(), flat.copy()
        one[7], one[8], two[8] = 41, 20, 20
        for power, first in ((P.POWER, [8, 7]), (1, [7, 8])):
            rank = P.ranking(P.mix([(one, 1), (two, 1)], power))
            self.assertEqual([g for g in rank if g in (7, 8)], first)

    def test_next_windows_picks(self):
        """a log written with two windows in flight has the same picks in all"""
        ws = windows(40, 3)
        self.file("a.txt", text(ws)), self.file("b.txt", text(ws, ahead=17))
        self.run_tool(self.out, f"{self.d}/a.txt=1")
        one = P.read_placement(self.out)
        self.run_tool(self.out, f"{self.d}/b.txt=1")
        self.assertEqual(P.read_placement(self.out), one)

    def test_a_part(self):
        ws = windows(30, 4)
        self.file("all.txt", text(ws)), self.file("part.txt", text(ws[10:20]))
        self.run_tool(self.out, f"{self.d}/all.txt@10-20=1")
        one = P.read_placement(self.out)
        self.run_tool(self.out, f"{self.d}/part.txt=1")
        self.assertEqual(P.read_placement(self.out), one)
        self.refused(("30 lines, not 31", ""), self.out, f"{self.d}/all.txt@0-31=1")
        self.file("spans", "3 7\n10 12\n\n25 30\n"), self.file("some.txt", text(ws[3:7] + ws[10:12] + ws[25:]))
        self.run_tool(self.out, f"{self.d}/all.txt@{self.d}/spans=1")
        one = P.read_placement(self.out)
        self.run_tool(self.out, f"{self.d}/some.txt=1")
        self.assertEqual(P.read_placement(self.out), one)
        for name, content, why in (("over", "3 7\n6 9\n", "runs into the next part"), ("back", "7 3\n", "is empty"), ("words", "3 seven\n", "two numbers a line")):
            self.file(name, content)
            self.refused((why, ""), self.out, f"{self.d}/all.txt@{self.d}/{name}=1")
        self.refused(("neither FROM-TO nor a file", ""), self.out, f"{self.d}/all.txt@3to7=1")

    def test_prompt_windows(self):
        ws = windows(9, 12)
        lines = text(ws).splitlines(True)
        self.file("v.txt", "".join(lines)), self.file("p.txt", "".join([lines[0].replace("V", "P", 1), *lines]))
        said = self.run_tool(self.out, f"{self.d}/p.txt=1")
        self.assertIn("9 windows", said), self.assertIn("(1 prompt windows left out)", said)
        one = P.read_placement(self.out)
        self.run_tool(self.out, f"{self.d}/v.txt=1")
        self.assertEqual(P.read_placement(self.out), one)

    def test_reads(self):
        ws = windows(4, 5)
        self.file("picks.bin", reads(ws, skip=(39,))), self.file("v.txt", text(ws))
        self.run_tool(self.out, f"{self.d}/picks.bin=1", f"{self.d}/v.txt=1")   # (layer 39: the windows' alone)
        both = P.read_placement(self.out)
        self.run_tool(self.out, f"{self.d}/v.txt=1")
        self.assertEqual(both, P.read_placement(self.out))
        self.file("late.txt", text(ws[2:]))
        self.run_tool(self.out, f"{self.d}/picks.bin@1200-=1", f"{self.d}/late.txt=1")
        late = P.read_placement(self.out)
        self.run_tool(self.out, f"{self.d}/late.txt=1")
        self.assertEqual(late, P.read_placement(self.out))
        self.refused(("no source knows anything of layer 39", "picks.bin"))

    @unittest.skipUnless(shutil.which("zstd"), "no zstd")
    def test_squeezed_parts(self):
        log = text(windows(12, 6)).encode()
        cuts = (0, len(log) // 3, 2 * len(log) // 3, len(log))   # (in the middle of a line)
        for i in range(3): self.file(f"r.txt.{i:03d}.zst", subprocess.run(["zstd", "-qc"], input=log[cuts[i]:cuts[i + 1]], capture_output=True, check=True).stdout)
        self.file("r.txt", log)
        self.run_tool(self.out, f"{self.d}/r.txt=1")
        one = P.read_placement(self.out)
        self.run_tool(self.out, f"{self.d}/r.txt.zst=1")
        self.assertEqual(P.read_placement(self.out), one)
        last = self.d / "r.txt.002.zst"
        last.write_bytes(last.read_bytes()[:-9])
        self.refused(("cannot read them to the end", "r.txt.zst"))
        (self.d / "r.txt.001.zst").unlink()
        self.refused(("part 001 is missing", "r.txt.zst"))

    def test_todays_file(self):
        """is what the tool compares with, and a file made of it alone has the same residents on any cards"""
        self.run_tool(self.out, f"{P.TODAY}=1")
        for (_, cut), room in P.RESIDENTS.items():
            self.assertEqual(*(P.residents(P.ranking(P.read_placement(f)), cut, room) for f in (self.out, P.TODAY)))
        said = self.run_tool("--check", P.TODAY, "--cards", "eight", "--cut", "22")
        self.assertIn("4400 + 3960 experts in VRAM", said)
        self.assertIn(" 0 of them not in today's start", said)

    # ---- what it refuses
    def test_logs(self):
        good = text(windows(20, 7))
        self.file("good.txt", good), self.run_tool(self.out, f"{self.d}/good.txt=1")
        for name, content, why in (("empty.txt", "", "no window"), ("cut.txt", good[:-40], "line 19 is cut short; what is before it: @0-19"), ("words.txt", good + "ready\n", "line 20 is no window"),
                                   ("wide.txt", good + "V 17 1:1\n", "rows, 21 for 21 lines"), ("none.txt", good + "V 0 1:1\n", "rows, 21 for 21 lines"), ("beyond.txt", good + "V 1 15360:1\n", "is no expert's picks"),
                                   ("odd.txt", good + "V 1 7:x\n", "is no expert's picks"), ("joined.txt", good.replace("\nV ", " V ", 1), "two windows in a line"),
                                   ("lost.txt", "".join(re.sub(r" 39\d\d:\d+", "", x) for x in good.splitlines(True)), "layer 10 has"),
                                   ("eight.txt", text([(r, {g: c + (g % 384 < 60) for g, c in p.items()}) for r, p in windows(20, 8)]), "another model's")):
            with self.subTest(name):
                self.file(name, content)
                self.refused((why, name))
        self.refused(("no such log", "gone.txt.zst")), self.refused(("no such log", "gone.txt"))

    def test_picks(self):
        good = reads(windows(2, 9))
        for name, content, why in (("cut.bin", good[:-1], "cut short"), ("head.bin", good + good[:20], "cut short"), ("tail.bin", good + good[:10], "cut short"), ("magic.bin", good + b"X" * 100, "no read at byte"),
                                   ("expert.bin", good[:64] + struct.pack("<H", 384) + good[66:], "expert 384"), ("layer.bin", reads(windows(2, 9), skip=(12,)), "no rows of layer 12")):
            with self.subTest(name):
                self.file(name, content)
                self.refused((why, name))

    def test_placements_and_weights(self):
        good = P.TODAY.read_bytes()
        for name, content, why in (("short.bin", good[:-4], "a placement has 122880"), ("long.bin", good + b"0000", "a placement has 122880"),
                                   ("blank.bin", good[:384 * 4] + bytes(384 * 4) + good[384 * 8:], "nothing is known of layer 1")):
            with self.subTest(name):
                self.file(name, content)
                self.refused((why, name))
        for weight in ("0", "-1", "nan", "inf"): self.refused(("a weight of", ""), self.out, f"{P.TODAY}={weight}")
        for power in ("0", "1.5"): self.refused(("--power", ""), self.out, "--power", power, f"{P.TODAY}=1")
        self.refused(("a placement has no parts", ""), self.out, f"{P.TODAY}@0-5=1")
        self.refused(("SOURCE=WEIGHT", ""), self.out, P.TODAY)
        self.refused(("no source knows anything of layer 0", ""), self.out)
        mine = self.file("mine.bin", good)
        self.refused(("not written over", ""), mine, f"{mine}=1")
        self.refused(("is not known here: --residents", ""), self.out, "--cards", "eight", "--cut", "23", f"{P.TODAY}=1")
        self.refused(("more than the stage has experts", ""), self.out, "--cards", "eight", "--cut", "22", "--residents", "8449,1", f"{P.TODAY}=1")

        self.refused(("--cut: the second stage", ""), self.out, "--cards", "eight", f"{P.TODAY}=1")
        self.refused(("--residents: two numbers", ""), self.out, "--residents", "4400", f"{P.TODAY}=1")

    def test_what_is_written(self):
        good = P.mix([(P.read_placement(P.TODAY), 1)])
        for bad in (good[:-1], [-1, *good[1:]], [1 << 32, *good[1:]]):
            with self.assertRaisesRegex(SystemExit, "no placement can hold"): P.write(self.out, bad)
        self.assertEqual(os.listdir(self.d), [])
        with mock.patch.object(P, "read_placement", return_value=[1, *good[1:]]), self.assertRaisesRegex(SystemExit, "does not read back"): P.write(self.out, good)

    # ---- the engine
    def test_model(self):
        src = (ROOT / "src/ds41_model.hpp").read_text()
        self.assertRegex(src, rf"\bNL = {P.NL};")
        self.assertRegex(src, rf"NEXP = {P.NE}, TOPK = {P.TOPK}, FF = 2304")
        self.assertRegex(src, r"\bN = 5120\b")

    @unittest.skipUnless(shutil.which("g++-14") or shutil.which("g++"), "no compiler")
    def test_engine_loads_it(self):
        """pool_rank as it stands in src/ds41_tier.cu and load_plan, on this file and today's, on six cards and on eight"""
        rank = re.search(r"^std::vector<ExpertId> pool_rank\(const Plan& p\) \{.*?^\}$", (ROOT / "src/ds41_tier.cu").read_text(), re.S | re.M)
        main = self.file("main.cpp", ENGINE % rank[0])
        self.file("a.txt", text(windows(50, 10, like=300)))
        self.run_tool(self.out, f"{P.TODAY}=0.6", f"{self.d}/a.txt=0.4")
        cc = shutil.which("g++-14") or shutil.which("g++")
        built = {n: subprocess.Popen([cc, "-O1", "-std=c++17", "-DFNX_DS41=1", "-DFNX_27B=0", "-DFNX_35B=0", "-DFNX_NANO=0", f"-DFNX_NCARD={n}", f'-DFNX_DIR="{ROOT}"', f"-I{ROOT}/src", "-o", str(self.d / f"load{n}"), str(main),
                                      *(str(ROOT / "src" / f) for f in ("ds41_model.cpp", "gguf.cpp", "expert_tier.cpp"))]) for n in (6, 8)}
        for n, run in built.items(): self.assertEqual(run.wait(), 0, f"{n} cards do not compile")
        for n, cut in ((6, 27), (8, 20), (8, 22)):
            for path in (self.out, P.TODAY):
                with self.subTest(cards=n, cut=cut, file=path.name):
                    said = subprocess.run([self.d / f"load{n}", str(cut)], env=dict(os.environ, FNX_EXPERT_ROUTES=str(path)), capture_output=True, text=True, check=True).stdout.split("\n")
                    of = lambda what: [int(x) for line in said if line.startswith(what) for x in line.split()[1:]]
                    mine = P.ranking(P.read_placement(path))
                    self.assertEqual(of("rank"), mine)
                    self.assertGreater(min(of("room")), 1000)
                    self.assertEqual(set(of("held")), P.residents(mine, cut, of("room")))


if __name__ == "__main__":
    unittest.main()
