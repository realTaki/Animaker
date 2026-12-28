"""Self-contained actual GLTFLoader page with exact external source/candidate payload."""
from common import *
import argparse,base64
def cfg_base(j):
 return dict(headNodes=P['native']['sceneHeadNodes'],nearNodes=P['native']['near'],paintNodes=P['native']['paintedNear'],nodeNames=[[i,n.get('name','')]for i,n in enumerate(j['nodes']) if 'mesh'in n],knots=[o['yaw']for o in P['trueSourceCamera']['fixedTrainingAnchors']])
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--mode',choices=['train','held','blink'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--candidate',type=Path);p.add_argument('--paint',type=Path);a=p.parse_args();j,b,h=glb(a.source,P['nativeGlbSha256']);c=cfg_base(j);c['mode']=a.mode
 if a.mode=='train':c['views']=[camera(f)for f in [0,50,80]]
 else:
  assert a.candidate and a.paint;glb(a.candidate);c['views']=[{**camera(f),'paintKey':f'f{f}'}for f in [0,25,35,50,65,72,80]];c['blinkTimes']=P['native']['blinkTimesSeconds'];c['blinkCam']={**at_yaw(45),'paintKey':'blink45'};c['sweep']=[{**at_yaw(f),'paintKey':f's{f}'}for f in range(97)];paint=json.loads(a.paint.read_text());c['paint']={k:v for k,v in paint.items()if (k=='blink45' if a.mode=='blink' else k!='blink45')}
 def payload(id,path):return f'<script type="application/octet-stream" id="{id}">'+base64.b64encode(path.read_bytes()).decode()+'</script>'
 s='<!doctype html><meta charset="utf-8"><title>LOADING</title><style>body{margin:0;background:#111}canvas{display:block}</style><body>'+payload('a',a.source)
 if a.candidate:s+=payload('c',a.candidate)
 s+='<script type="application/json" id="config">'+json.dumps(c,separators=(',',':'))+'</script><script>'+(D/'viewer.js').read_text()+'</script>'
 a.out.write_text(s)
if __name__=='__main__':main()
