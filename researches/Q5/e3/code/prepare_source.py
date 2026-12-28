"""Use the same exact shared Blender source inspector for the authorized Fischl FBX."""
from pathlib import Path
import hashlib
import os

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]
SOURCE=REPO/"researches/Q1/e4/boundary-band/inspect_source.py"
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=="f1b56e09a7e4f06b810af525ed042e2139804c1d6062a1a64536c016e1080d00"
# The original Fischl and later Barbara inspectors have the same extraction
# implementation. Only the source identity and external directory differ.
text=SOURCE.read_text()
replacements={
    "ANIMAKER_BARBARA_PREPARE_DIR":"ANIMAKER_FISCHL_PREPARE_DIR",
    "ANIMAKER_BARBARA_FBX":"ANIMAKER_FISCHL_FBX",
    "27d225483af9bf96186000e7f12e8dee76efae73c4b833faeb1c322adf2e0e98":"6902ca6811b5251e594e0087e9bebaac699689bc784821c42013b2d14fd6ed5f",
    "Barbara Default 10000014":"Fischl Default 10000031",
    "/gi/10000014":"/gi/10000031",
}
for a,b in replacements.items():
    assert text.count(a)==1
    text=text.replace(a,b)
p=Path(os.environ["ANIMAKER_FISCHL_PREPARE_DIR"]).resolve()
if p==REPO or REPO in p.parents:
    raise ValueError("Prepare actual private source outside the repository")
exec(compile(text,str(SOURCE),"exec"),{"__file__":str(SOURCE)})
