"""A public artifact contains exactly curated progress files, never repo inputs."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

SOURCE = Path(__file__).resolve().parent
FIXED = {"index.html", "styles.css", "app.js", "data.json", "favicon.svg", ".nojekyll"}

def validate_experiment_details(manifest, repository):
    """Every visible experiment has bilingual, source-linked explanation."""
    seen = set()
    fields = {"question", "comparison", "criteria", "conclusion"}
    for question in manifest["questions"]:
        for experiment in question["experiments"]:
            qid, eid = question["id"], experiment["id"]
            key = qid + "/" + eid
            if key in seen:
                raise ValueError(f"Duplicate experiment card: {key}")
            seen.add(key)
            details = experiment.get("details")
            if not isinstance(details, dict) or set(details) != fields | {"evidence"}:
                raise ValueError(f"Missing or invalid experiment detail fields: {key}")
            for field in fields:
                value = details[field]
                if (not isinstance(value, dict) or set(value) != {"en", "zh"}
                        or any(not isinstance(v, str) or not v.strip() for v in value.values())):
                    raise ValueError(f"Missing bilingual {field}: {key}")
            evidence = details["evidence"]
            if evidence != experiment["link"] or not isinstance(evidence, str):
                raise ValueError(f"Evidence differs from card link: {key}")
            path = Path(evidence)
            if (path.is_absolute() or ".." in path.parts
                    or path.parts[:3] != ("researches", qid, eid)
                    or not (repository / path).is_file()):
                raise ValueError(f"Unavailable experiment evidence: {key}")
    if not seen:
        raise ValueError("No experiment cards")
    return len(seen)


def validate_figure_context(manifest, site_directory, public_paths):
    """Each curated figure belongs to exactly one existing experiment card."""
    cards = {q["id"] + "/" + e["id"] for q in manifest["questions"] for e in q["experiments"]}
    seen = set()
    for figure in manifest["figures"]:
        fid = figure["id"]
        if not re.fullmatch(r"[a-z0-9-]+", fid) or fid in seen:
            raise ValueError(f"Invalid or duplicate research figure ID: {fid}")
        seen.add(fid)
        if figure["qid"] not in cards:
            raise ValueError(f"Orphan research figure: {fid}")
        for key in ("title", "caption"):
            text = figure.get(key)
            if (not isinstance(text, dict) or set(text) != {"en", "zh"}
                    or any(not isinstance(v, str) or not v.strip() for v in text.values())):
                raise ValueError(f"Missing bilingual figure {key}: {fid}")
        rel = f"assets/{fid}.webp"
        if rel not in public_paths or not (site_directory / rel).is_file():
            raise ValueError(f"Unavailable curated research figure: {fid}")
    return len(seen)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 site/stage.py OUTPUT")
    output = Path(sys.argv[1]).resolve()
    if output == SOURCE or SOURCE in output.parents or output in SOURCE.parents:
        raise SystemExit("Stage must be separate from the source directory")
    manifest = json.loads((SOURCE / "data.json").read_text(encoding="utf-8"))
    count = validate_experiment_details(manifest, SOURCE.parent)
    print(f"Bilingual experiment details verified: {count}")
    paths = (SOURCE / "public-files.txt").read_text(encoding="utf-8").splitlines()
    figures = validate_figure_context(manifest, SOURCE, set(paths))
    print(f"Curated figures mapped to experiment cards: {figures}")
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
