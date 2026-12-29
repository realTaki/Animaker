from pathlib import Path
import hashlib,json,numpy as np
source=Path('private-input/PC-source-private.npz')
receipt=source.with_name('PC-source-receipt.json')
s=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert s(source)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'
assert s(receipt)=='99cc4e1111918b4249ef69892eec88835f9c5720e44d719764045718d27167be'
z=np.load(source,allow_pickle=False)
keys=['P','F','N','W','bind','parent','joints']
data={k:z[k] for k in keys}
out=Path(__file__).parent
np.savez_compressed(out/'native-geometry.npz',**data)
(out/'source-receipt.json').write_bytes(receipt.read_bytes())
(out/'input-lineage.json').write_text(json.dumps({'origin':'actual SiroinoSotai PC native CC0 FBX, not generated','original_fbx_sha256':json.loads(receipt.read_text())['source_sha'],'original_npz_sha256':s(source),'receipt_sha256':s(receipt),'transferred_npz_sha256':s(out/'native-geometry.npz'),'exact_original_arrays':{k:{'shape':data[k].shape,'dtype':str(data[k].dtype),'sha256':hashlib.sha256(data[k].tobytes()).hexdigest()} for k in keys},'excluded':['texture','UV','morphs','animation','whole repository'],'source_license_provenance':'prior Q9/e13 actual SiroinoSotai CC0 source audit; original archive c4ec2093659a75ca0c69ff18bed15ccd5f9d1a87136eded2d6c47bed63321c0a; preserved original'},indent=2)+'\n')
