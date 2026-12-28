"""A public artifact contains exactly curated progress files, never repo inputs."""
import hashlib
from pathlib import Path
import re
import shutil
import sys

SOURCE = Path(__file__).resolve().parent
FIXED = {"index.html", "styles.css", "app.js", "data.json", "favicon.svg", ".nojekyll"}

def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 site/stage.py OUTPUT")
    output = Path(sys.argv[1]).resolve()
    if output == SOURCE or SOURCE in output.parents or output in SOURCE.parents:
        raise SystemExit("Stage must be separate from the source directory")
    paths = (SOURCE / "public-files.txt").read_text(encoding="utf-8").splitlines()
    if len(paths) != len(set(paths)) or set(paths) & FIXED != FIXED:
        raise SystemExit("Missing or duplicate required public files")
    if any(p not in FIXED and not re.fullmatch(r"assets/[a-z0-9-]+\.webp", p) for p in paths):
        raise SystemExit("Only explicit static UI and curated ordinary screenshot WebPs may be deployed")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit("Refuse to overwrite a nonempty stage")
    for rel in paths:
        source = SOURCE / rel
        if not source.is_file() or source.is_symlink() or source.resolve() != source:
            raise SystemExit(f"Missing or indirect public file: {rel}")
        if source.stat().st_size > 2_000_000:
            raise SystemExit(f"Public file exceeds curated size cap: {rel}")
        target=output/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        print(hashlib.sha256(target.read_bytes()).hexdigest(),rel)
    actual = {str(p.relative_to(output)) for p in output.rglob('*') if p.is_file()}
    if actual != set(paths):
        raise SystemExit("Unexpected staged files")
    print(f"Curated public artifact verified: {len(actual)} files")
if __name__ == "__main__": main()
