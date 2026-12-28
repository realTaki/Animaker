"""Resolve frozen historical public-sheet identities against the current task layout.

The receipt's source string is its frozen identity, not a current filesystem path.
No model, historical solver or input bytes are changed by this adapter.
"""
from pathlib import Path
import hashlib

HISTORICAL_TO_CURRENT = {
    "scratch/manju/inputs/views/head-with-hair/generated-eight-view.png":
        "tasks/manju/inputs/views/head-with-hair/generated-eight-view.png",
    "scratch/pilot/inputs/views/head-with-hair/head-eight-view.png":
        "tasks/pilot/inputs/views/head-with-hair/head-eight-view.png",
    "references/hjt/generated/head-with-hair-eight-view-ai.png":
        "references/hjt/generated/head-with-hair-eight-view-ai.png",
}
EXPECTED_SHEETS = {
    "manju_head_hair": "scratch/manju/inputs/views/head-with-hair/generated-eight-view.png",
    "pilot_head_hair": "scratch/pilot/inputs/views/head-with-hair/head-eight-view.png",
    "lumine_ai_head_hair": "references/hjt/generated/head-with-hair-eight-view-ai.png",
}

def resolve_sheet(repo: Path, historical: str, expected_sha: str) -> Path:
    """Prefer the current task layout; check the actual bytes, never guess/search.

    The old path is supported only for an actual historical checkout where the
    current path is absent; a wrong current file never falls back to the old one.
    """
    if historical not in HISTORICAL_TO_CURRENT:
        raise ValueError(f"Unknown frozen public-sheet identity: {historical}")
    current = repo / HISTORICAL_TO_CURRENT[historical]
    old = repo / historical
    path = current if current.is_file() else old if old.is_file() else None
    if path is None:
        raise FileNotFoundError(f"Missing pinned public sheet: {current}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha:
        raise ValueError(f"Public-sheet hash mismatch at {path}: {digest} != {expected_sha}")
    return path
