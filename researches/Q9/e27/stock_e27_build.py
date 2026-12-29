"""Actual ordinary stock static viewer from same prior exact source; reference/arm rows and real e27 camera."""
from pathlib import Path
import sys,json,hashlib,base64,subprocess
import numpy as np
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_PRIOR_GARMENT_STUDY}')
from e27_roster import STOCK_STATES,STOCK_VIEWS
CAN=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(CAN/'base/qa'))
from posed_glb import PosedGLB
sha=lambda b:hashlib.sha256(b).hexdigest()
src=(BASE/'stock.mjs').read_bytes();assert sha(src)=='a5911711f110243476c7bfb9474ac4a127e77bcbc726b1cd2a3499b444399fe2';s=src.decode()
changes=[('r.setSize(S*4,S*2)','r.setSize(S*4,S*3)'),("A_equals_B_native:cfg.A_equals_B_native,A_equals_B_static:cfg.A_equals_B_static,",""),("const views=[{pose:'rest',yaw:15,tilt:0},{pose:'rest',yaw:135,tilt:0},{pose:'left_forward40',yaw:75,tilt:0},{pose:'mixed_walk',yaw:225,tilt:-15}];",'const views='+json.dumps(STOCK_VIEWS,separators=(',',':'))+';'),("for(let j=0;j<2;j++){let k=['source','A'][j]","for(let j=0;j<3;j++){let k=['source','A','B'][j]"),('(1-j)*S','(2-j)*S'),('s=.18','s=.17'),('center=new T.Vector3(0,.710,.015)','center=new T.Vector3(.055,.427,.015)')]
for old,new in changes:
 assert s.count(old)==(2 if old=='(1-j)*S'else 1),(old,s.count(old));s=s.replace(old,new)
(D/'stock-e27.mjs').write_text(s);cdp=(BASE/'stock-cdp.py').read_bytes();assert sha(cdp)=='9a2d65215105d6bf51e70c4b80aea34c5a97798c6d392401260adb4948edecd9';c=cdp.decode();assert c.count("'height':768")==1;(D/'stock-cdp.py').write_text(c.replace("'height':768","'height':1152"))
if not (D/'node_modules').exists():(D/'node_modules').symlink_to(CAN/'node_modules')
subprocess.run([str(CAN/'node_modules/.bin/esbuild'),str(D/'stock-e27.mjs'),'--bundle','--format=esm','--minify','--outfile='+str(D/'stock-bundle.js')],check=True)
cfg={'assets':{},'sha':{},'expected':{}}
for pose in STOCK_STATES:
 for k in ('source','A','B'):
  id=k+'-'+pose;f=D/'private'/f'{id}-static.glb';raw=f.read_bytes();cfg['assets'][id]=base64.b64encode(raw).decode();cfg['sha'][id]=sha(raw);g=PosedGLB(f);cfg['expected'][id]={n.split('/')[0]:sha(g.array(p['attributes']['POSITION']).astype('<f4').tobytes())for _,_,n,p in g.surfaces()}
out=Path(sys.argv[1]);(out/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
