from pathlib import Path
import hashlib,json
D=Path(__file__).parent;p=D/'donor-qualification.json';j=json.loads(p.read_text())
j['exact_private_original_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
j['public_note']='Generated source native owner ordinals omitted; measured donor qualification scalars and exact private hashes retained.'
for v in j['sources'].values():
    for r in v['rows']:r.pop('owner')
(D/'donor-qualification-public.json').write_text(json.dumps(j,indent=2)+'\n')
