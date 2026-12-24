"""data/ds41-start/REBUILD.sh with a stand-in for placement.py, in a tree of its own: it says whether the result is the file in data/, and never writes over that."""
import os, shutil, subprocess, sys, tempfile, unittest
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
