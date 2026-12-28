"""A public artifact contains exactly curated progress files, never repo inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import struct

SOURCE = Path(__file__).resolve().parent
FIXED = {"index.html", "styles.css", "app.js", "data.json", "favicon.svg", ".nojekyll", "viewer.js"}
MODELS = {"models/pilot.glb", "models/manju.glb", "models/willow.glb"}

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



def native_glb_roster(path):
    """Read only the self-contained GLB JSON; never fetch external assets."""
    data = path.read_bytes()
    if len(data) < 20 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("Invalid featured GLB")
    count, chunk_type = struct.unpack_from("<I4s", data, 12)
    if chunk_type != b"JSON" or count + 20 > len(data):
        raise ValueError("Invalid featured GLB JSON")
    doc = json.loads(data[20:20 + count])
    for resource in doc.get("images", []) + doc.get("buffers", []):
        if "uri" in resource and not resource["uri"].startswith("data:"):
            raise ValueError("External featured GLB resource")
    parts = triangles = 0
    nodes = doc.get("nodes", [])
    pending = list(doc["scenes"][doc.get("scene", 0)]["nodes"])
    shown = set()
    while pending:
        node_index = pending.pop()
        if node_index in shown:
            continue
        shown.add(node_index)
        node = nodes[node_index]
        pending.extend(node.get("children", []))
        if "mesh" in node:
            for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                if primitive.get("mode", 4) != 4:
                    raise ValueError("Featured model must use indexed triangle surfaces")
                accessor = primitive.get("indices", primitive["attributes"]["POSITION"])
                parts += 1
                triangles += doc["accessors"][accessor]["count"] // 3
    joints = {j for skin in doc.get("skins", []) for j in skin["joints"]}
    return {"parts": parts, "triangles": triangles, "skinJoints": len(joints), "clips": len(doc.get("animations", []))}


def validate_featured_roles(manifest, site_directory, repository, public_paths, receipt):
    """One approved self-contained native model and exact static images per home role."""
    seen = set()
    models = {}
    for role in manifest["roles"]:
        rid = role["id"]
        f = role.get("featured")
        if rid in seen or not isinstance(f, dict):
            raise ValueError(f"Missing or repeated featured role: {rid}")
        seen.add(rid)
        status = f.get("statusLabel")
        if (not isinstance(status, dict) or set(status) != {"en", "zh"}
                or any(not isinstance(v, str) or not v.strip() for v in status.values())):
            raise ValueError(f"Featured role requires bilingual scope: {rid}")
        selected = f.get("from")
        if selected == "complete":
            model = role["snapshot"]["glbSHA256"]
            record = role["snapshot"]["sourceReceipt"]
        else:
            states = [st for st in role.get("researchStates", []) if st["id"] == selected]
            if len(states) != 1:
                raise ValueError(f"Unknown featured role version: {rid}")
            model = states[0].get("provenance", {}).get("glbSHA256")
            record = states[0].get("evidencePath")
        if (not isinstance(model, str) or not re.fullmatch(r"[0-9a-f]{64}", model)
                or f.get("sourceModelSHA256") != model or f.get("recordPath") != record):
            raise ValueError(f"Featured model/record identity mismatch: {rid}")
        rec = receipt.get("roles", {}).get(rid, {})
        if (rec.get("selectedFrom") != selected or rec.get("modelSHA256") != model
                or rec.get("recordPath") != record or rec.get("native") != f.get("native")
                or rec.get("bytes") != f.get("bytes")):
            raise ValueError(f"Featured receipt identity mismatch: {rid}")
        for key in ("reference", "preview", "hero"):
            path = f.get(key)
            if (not isinstance(path, str) or not re.fullmatch(r"assets/[a-z0-9-]+\.webp", path)
                    or path not in public_paths or not (site_directory / path).is_file()
                    or hashlib.sha256((site_directory / path).read_bytes()).hexdigest() != rec.get(key+"SHA256")):
                raise ValueError(f"Unavailable or mismatched featured asset: {rid}")
        for raw in (record, role.get("links")):
            path = Path(raw)
            if (path.is_absolute() or ".." in path.parts or path.parts[:2] != ("tasks", rid)
                    or not (repository / path).is_file()):
                raise ValueError(f"Unavailable featured role record: {rid}")
        rel = Path(f["modelSource"])
        source = repository / rel
        public = f"models/{rid}.glb"
        if (rel.is_absolute() or ".." in rel.parts or rel.parts[:2] != ("tasks", rid)
                or rel.suffix != ".glb" or not source.is_file() or source.is_symlink()
                or source.resolve() != source or f.get("publicModel") != public or public not in public_paths
                or source.stat().st_size != f["bytes"] or source.stat().st_size > 30_000_000
                or hashlib.sha256(source.read_bytes()).hexdigest() != model):
            raise ValueError(f"Unavailable or mismatched featured GLB: {rid}")
        if native_glb_roster(source) != f["native"] or not f["native"]["skinJoints"]:
            raise ValueError(f"Featured GLB native roster mismatch: {rid}")
        models[public] = source
    if seen != {"pilot", "manju", "willow"} or set(receipt["roles"]) != seen:
        raise ValueError("Expected exactly the three curated home roles")
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--viewer-bundle", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    bundle = args.viewer_bundle.resolve()
    if output == SOURCE or SOURCE in output.parents or output in SOURCE.parents:
        raise SystemExit("Stage must be separate from the source directory")
    manifest = json.loads((SOURCE / "data.json").read_text(encoding="utf-8"))
    count = validate_experiment_details(manifest, SOURCE.parent)
    print(f"Bilingual experiment details verified: {count}")
    paths = (SOURCE / "public-files.txt").read_text(encoding="utf-8").splitlines()
    receipt = json.loads((SOURCE / "home-presentation-receipt.json").read_text(encoding="utf-8"))
    featured = validate_featured_roles(manifest, SOURCE, SOURCE.parent, set(paths), receipt)
    print(f"Exact curated native home models verified: {len(featured)}")
    figures = validate_figure_context(manifest, SOURCE, set(paths))
    print(f"Curated figures mapped to experiment cards: {figures}")
    if len(paths) != len(set(paths)) or not (FIXED | MODELS) <= set(paths):
        raise SystemExit("Missing or duplicate required public files")
    if any(p not in (FIXED | MODELS) and not re.fullmatch(r"assets/[a-z0-9-]+\.webp", p) for p in paths):
        raise SystemExit("Only explicit UI, curated screenshots and the three approved native viewer models may be deployed")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit("Refuse to overwrite a nonempty stage")
    for rel in paths:
        source = featured[rel] if rel in featured else bundle if rel == "viewer.js" else SOURCE / rel
        if not source.is_file() or source.is_symlink() or source.resolve() != source:
            raise SystemExit(f"Missing or indirect public file: {rel}")
        if source.stat().st_size > (30_000_000 if rel in MODELS else 2_000_000):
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
