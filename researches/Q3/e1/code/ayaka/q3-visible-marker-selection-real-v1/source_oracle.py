"""Reuse actual already-shared Ayaka source renderer; no duplicated role/source geometry."""
from pathlib import Path
import importlib.util
p=Path(__file__).resolve().parent.parent/'q3-adaptive-camera-real-v1/capture.py'
spec=importlib.util.spec_from_file_location('actual_ayaka_source_oracle',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
source,render,oracle_visible=m.source,m.render,m.oracle_visible
