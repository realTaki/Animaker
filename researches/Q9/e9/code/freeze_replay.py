"""Portable candidate-lock adapter, matching original file roster with public-safe plan and fresh actual receipts."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=json.load(open(R/'candidate'/'native-receipt.json'));assert not (R/'evaluation').exists()
 files=['prospective-plan.json','prepare.py','construct_A.py','construct_B.py','map_attributes.py','export_native.py','evaluate_physical.py','score_bvh.py','prereg-build.sha256','prereg-transfer.sha256','source/hand-private.npz','source/source-receipt.json','candidate/A-physical-private.npz','candidate/B-physical-private.npz','candidate/B-semantic-private.json','candidate/A-build.json','candidate/B-build.json','candidate/A-transfer-private.npz','candidate/B-transfer-private.npz','candidate/transfer-receipt.json','candidate/A-native.glb','candidate/B-native.glb','candidate/native-receipt.json']
 (R/'candidate'/'freeze.json').write_text(json.dumps(dict(scope='Exact actual A/B fit/export frozen before any held real pose. Public-safe prospectively locked source plan, same scientific values. B bind hard outcome historical negative; no refit.',actualNative={k:v['actualGLBSHA256'] for k,v in p.items()},files={f:sha(R/f) for f in files}),indent=2))
if __name__=='__main__':main()
