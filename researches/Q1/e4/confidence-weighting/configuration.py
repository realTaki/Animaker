"""Private external inputs with strict identity checks; never download source assets."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_FIELDS = {"face_generated", "tail_generated", "face_truth_root", "tail_source_part", "tail_front_mask"}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def paths():
    config = Path(os.environ["ANIMAKER_CONFIDENCE_CONFIG"]).resolve()
    data = json.loads(config.read_text())
    if set(data) != EXPECTED_FIELDS or not all(isinstance(v, str) and v for v in data.values()):
        raise ValueError("Expected the five explicitly authorized input paths in config.example.json")
    return {k: (config.parent / Path(v).expanduser()).resolve() for k,v in data.items()}

def run_directory():
    return Path(os.environ["ANIMAKER_CONFIDENCE_RUN"]).resolve()

def validate_known_inputs(name):
    """Called only after candidate freeze, independent true-source files are never fit inputs."""
    p = paths()
    known = json.loads((HERE/"recorded-result.json").read_text())[name]["known_source_lineage"]
    if name == "face_shell":
        root = p["face_truth_root"]
        order=[-157.5,-112.5,-67.5,-30,-22.5,22.5,30,67.5,112.5,157.5]
        filenames=[root/"fit_horizontal/face_bare/mask-p000-ep000.png"]
        for a in order:
            label=("m" if a<0 else "p")+f"{int(abs(a)):03d}"+("d5" if abs(a)%1 else "")
            filenames.append(root/"held_yaw/face_bare"/f"mask-{label}-ep000.png")
        actual = [sha(x) for x in filenames]
        if actual != known["source_mask_sha256"] or sha(root/"camera-and-source-receipt.json") != known["camera_receipt_sha256"]:
            raise ValueError("Exact face-source masks/camera receipt required")
    elif name == "tail":
        if sha(p["tail_source_part"]) != known["source_part_sha256"] or sha(p["tail_front_mask"]) != known["source_front_mask_sha256"]:
            raise ValueError("Exact tail-source part and frontal mask required")
    else:
        raise ValueError("Unknown recorded source case")
