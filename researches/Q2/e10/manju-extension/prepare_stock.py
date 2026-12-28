import argparse,base64,hashlib,json
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--frozen',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
f=json.load(open(a.frozen/'freeze.json'));cams=json.load(open(a.study/'registered-cameras.json'))['frames'];payload=[a.study/'native-face-template'/'native-face.glb',a.frozen/'B-front.glb',a.frozen/'C-two-view.glb']
shas=[f['base_sha256'],f['arms']['B-front']['glb_sha256'],f['arms']['C-two-view']['glb_sha256']];tags=[];roster=[]
for i,(p,h) in enumerate(zip(payload,shas)):
    assert sha(p)==h;k=f'p{i}';tags.append(f'<script type="application/octet-stream" id="{k}">{base64.b64encode(p.read_bytes()).decode()}</script>');roster.append(dict(id=k,sha=h))
out='<!DOCTYPE html><html><head><meta charset="utf-8"><title>Loading</title></head><body>'+''.join(tags)+f'<script type="application/json" id="camera-roster">{json.dumps(cams)}</script><script type="application/json" id="payload-roster">{json.dumps(roster)}</script><script type="module">'+a.bundle.read_text()+'</script></body></html>'
a.output.write_text(out);print('Exact payloads',shas)
