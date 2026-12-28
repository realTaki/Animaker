from pathlib import Path
import base64,json,argparse
from experiment import SPECS
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
d=json.loads((a.run/'results.json').read_text());assets={}
for role,r in d['roles'].items():
 for arm,x in r['normal_only_glb_receipts'].items():
  k=role+'-'+arm
  assets[k]={**x,'name':SPECS[role][1],'base64':base64.b64encode((a.run/'derivatives'/f'{k}.glb').read_bytes()).decode()}
s='<html><head><meta charset="utf-8"></head><body><script id="assets" type="application/json">'+json.dumps(assets)+'</script><script type="module">'+a.bundle.read_text()+'</script></body></html>'
a.out.write_text(s)
