"""Show that the host wiring contract catches switches lost in the CUDA calls."""
from pathlib import Path
import subprocess

engine = Path("src/ds41_engine.cu")
original = engine.read_text()
mutants = (
    ("const bool seed = ds41::seed_draft_window(picture);", "const bool seed = !picture;"),
    ("pending,seed,share,picture", "pending,!picture,share,picture"),
    ("if(seed&&b.draft_seed){\n        seed_descriptors", "if(!picture&&b.draft_seed){\n        seed_descriptors"),
    ("if(seed&&b.draft_seed)b.draft_seed->join_seed()", "if(!picture&&b.draft_seed)b.draft_seed->join_seed()"),
)
subprocess.run(["bin/ds41_contract_test"], check=True)
try:
    for old, new in mutants:
        assert original.count(old) == 1, old
        engine.write_text(original.replace(old, new))
        check = subprocess.run(["bin/ds41_contract_test"], capture_output=True, text=True)
        assert check.returncode != 0 and "the picture draft switch must reach" in check.stdout + check.stderr, check
        print("PASS wiring mutation", new.splitlines()[0])
finally:
    engine.write_text(original)
