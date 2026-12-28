from pathlib import Path
import argparse,hashlib,json,base64
D=Path(__file__).resolve().parent/'run';p=argparse.ArgumentParser();p.add_argument('--html',type=Path,required=True);a=p.parse_args();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
glbs={id:D/'exports'/f'{id}-actual.glb' for id in ['A','B','C']};man={id:sha(p)for id,p in glbs.items()};(D/'viewer-glb-manifest.json').write_text(json.dumps(man,indent=2)+'\n')
html='<html><head><title>loading</title></head><body>'+''.join('<script type="application/octet-stream" id="'+i+'">'+base64.b64encode(p.read_bytes()).decode()+'</script>'for i,p in glbs.items())+'<script type="application/json" id="observations">'+(D/'observation/packet.json').read_text()+'</script><script>'+(D/'viewer.js').read_text()+'</script></body></html>'
a.html.write_text(html)
