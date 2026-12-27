"""data/ds41-start/REBUILD.sh with a stand-in for placement.py, in a tree of its own: it says whether the result is the file in data/, and never writes over that."""
import os, shutil, struct, subprocess, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Rebuild(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "data/ds41-start").mkdir(parents=True)
        (self.root / "picks").mkdir()
        self.script = shutil.copy(ROOT / "data/ds41-start/REBUILD.sh", self.root / "data/ds41-start/REBUILD.sh")
        self.start = self.root / "data/expert-routes-ds41.bin"
        self.start.write_bytes(b"the start")
        self.tool = self.root / "tool.py"

    def rebuild(self, makes, *out):
        self.tool.write_text(f"import sys\nopen(sys.argv[1], 'wb').write({makes!r})\n")
        r = subprocess.run(["bash", self.script, str(self.root / "picks"), *map(str, out)], env={**os.environ, "PLACEMENT": str(self.tool)}, capture_output=True, text=True, timeout=60)
        self.assertEqual(self.start.read_bytes(), b"the start", "the file in data/ was written")
        return r.returncode, r.stdout + r.stderr

    def test_default_generator(self):
        bench = self.root / "serve/ds41"
        bench.mkdir(parents=True)
        shutil.copy(ROOT / "serve/ds41/placement.py", bench)

        # Each condensed recording ranks expert 0 first in every layer. Mixing
        # the recordings keeps that distribution and zeroes the prompt half.
        layer = struct.pack("<384I", 1 << 31, *([0] * 383))
        expected = layer * 40 + bytes(40 * 384 * 4)
        self.start.write_bytes(expected)
        sources = """
            thinking answers replies reads-a reads-b
            text-lru text-js text-rust text-csv text-sql text-review text-toposort
            text-edits text-intervals text-code2048 text-long_py text-story
            text-plan text-german text-letter text-tides text-maths text-long_doc
        """.split()
        # The short reads are PICK recordings in the source mix. Use one row
        # per layer with all six picks at expert 0 to exercise that reader too.
        picks = b"".join(struct.pack("<4i48x6H", 0x4B434950, i, 0, 1, *([0] * 6)) for i in range(40))
        for source in sources:
            (self.root / "picks" / f"{source}.bin").write_bytes(picks if source.startswith("reads-") else expected)
        out = self.root / "built.bin"
        env = dict(os.environ)
        env.pop("PLACEMENT", None)
        result = subprocess.run(
            ["bash", self.script, str(self.root / "picks"), str(out)],
            env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("byte for byte", result.stdout)
        self.assertEqual(out.read_bytes(), expected)
        self.assertEqual(self.start.read_bytes(), expected)

    def test_what_it_says_and_writes(self):
        for makes, rc in ((b"the start", 0), (b"another one", 1)):
            for out in ((), (self.root / "out.bin",)):
                with self.subTest(makes=makes, out=out):
                    got, said = self.rebuild(makes, *out)
                    self.assertEqual((got, "byte for byte" in said), (rc, rc == 0), said)
                    self.assertTrue(all(o.read_bytes() == makes for o in out))

    def test_it_never_writes_what_it_compares_with(self):
        link = self.root / "link.bin"
        link.symlink_to(self.start)
        for out in (self.start, link, self.root / "picks/../data/expert-routes-ds41.bin"):
            for makes in (b"the start", b"another one"):
                with self.subTest(out=out, makes=makes):
                    self.assertEqual(self.rebuild(makes, out)[0], 2)


if __name__ == "__main__":
    unittest.main()
