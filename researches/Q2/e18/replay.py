"""Replay only the exact locally acquired CC0 source audit; no downloads or raw export."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys

HERE = Path(__file__).resolve().parent
PROVENANCE = json.loads((HERE / "receipts/source-provenance.json").read_text())
FONT = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()

def verify(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"Hash differs: {path.name}: {actual}")
    return actual

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path, help="Local directory with five verified original archives/VRM (see provenance)")
    p.add_argument("--out", required=True, type=Path, help="New, non-existing local output directory")
    p.add_argument("--repo", type=Path, default=HERE.parents[2], help="Checkout with the pinned shared QA helpers")
    p.add_argument("--check-only", action="store_true", help="Validate exact local input and code hashes, perform no audit")
    a = p.parse_args()
    inputs, repo, out = a.inputs.resolve(), a.repo.resolve(), a.out.resolve()
    for name, rec in PROVENANCE["source_archive_inputs"].items():
        f = inputs / name
        if f.stat().st_size != rec["bytes"]:
            raise ValueError(f"Input size differs: {name}")
        verify(f, rec["sha256"])
    for name, rec in PROVENANCE["code_lineage"].items():
        verify(HERE / "code" / name, rec["archived_sha256"])
    for path, digest in PROVENANCE["shared_helpers_sha256"].items():
        verify(repo / path, digest)
    verify(FONT, PROVENANCE["font"]["sha256"])
    if a.check_only:
        print("Exact local inputs, code, shared helpers, font verified. No source audit executed.")
        return
    out.mkdir(parents=True, exist_ok=False)
    (out / "private").mkdir()
    for name in PROVENANCE["source_archive_inputs"]:
        (out / "private" / name).symlink_to(inputs / name)
    env = os.environ.copy()
    env.update(ANIMAKE_DONOR_WORK=str(out), ANIMAKE_QA_DIR=str(repo / "base/qa"),
               PYTHONDONTWRITEBYTECODE="1")
    # Import-only use of the binary FBX parser: never invoke its historical geometry extractor.
    for name in ["inspect_donor_blend.py", "donor_audit.py", "donor_preview.py", "girla_audit.py"]:
        with (out / f"{name}.log").open("wb") as log:
            subprocess.run([sys.executable, str(HERE / "code" / name)], cwd=out,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    expected = PROVENANCE["expected_outputs_sha256"]
    receipt = {}
    all_match = True
    for name, digest in expected.items():
        actual = sha(out / "private" / name)
        receipt[name] = {"expected": digest, "actual": actual, "exact": actual == digest}
        all_match &= actual == digest
    (out / "replay-receipt.json").write_text(json.dumps({"scope": "Actual same-source CPU replay", "outputs": receipt, "all_exact": all_match}, indent=2)+"\n")
    print(json.dumps(receipt, indent=2))
    if not all_match:
        raise SystemExit("Source replay differs from historical bytes; inspect receipt. Original records were not changed.")

if __name__ == "__main__":
    main()
