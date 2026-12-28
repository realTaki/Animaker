"""Terminal hair hooks from actual source rear f599 observed curl endpoints.
No additional vertices/faces. Preserve body of each original leaf. The final
section centers follow cubic Bezier, and their existing thin crescent rings
are rotated along the true terminal tangent, width bounded by curvature.
"""
from pathlib import Path
import json,hashlib
import numpy as np
P=Path(__file__).resolve().parent.parent;D=P/'dist';q=json.loads((D/'groom-G28.json').read_text());a=json.loads((D/'groom-G28-authoring.json').read_text());ar={v['name']:v for v in a['parts']};records=[]
# Hand-observed f599 rear terminal curl directions in original 460x530 crop.
# Lower inner controls trace the dip before tip. Right outer previously ended
# at x313, but source visible outer tip actually curls toward x364,y371.
controls={'R1':([102,365],[118,355]),'R2':([147,375],[144,382]),'R4':([282,384],[288,390]),'R5':([345,381],[364,371]),'R6':([224,411],[238,409])}
def pix(p,z):return np.array([(230-p[0])*.002,1.789-(p[1]-53)*.002,z])
def cubic(p,t):return (1-t)**3*p[0]+3*(1-t)**2*t*p[1]+3*(1-t)*t*t*p[2]+t**3*p[3]
def derivative(p,t):return 3*(1-t)**2*(p[1]-p[0])+6*(1-t)*t*(p[2]-p[1])+3*t*t*(p[3]-p[2])
def second(p,t):return 6*(1-t)*(p[2]-2*p[1]+p[0])+6*t*(p[3]-2*p[2]+p[1])
for m in q['meshes']:
 code=m['name'].split()[0]
 if code not in controls:continue
 v=np.array(m['P']);r=v[1:-1].reshape(-1,12,3);C=(r[:,3]+r[:,9])/2;k=6;anchor=len(r)-k-1;p0=C[anchor];oldtip=v[-1].copy();prev=C[anchor]-C[anchor-1];v0=prev/max(np.linalg.norm(prev),1e-12);p3=pix(controls[code][1],oldtip[2]);p2=pix(controls[code][0],oldtip[2]-.006);p1=p0+.032*v0;cp=np.vstack([p0,p1,p2,p3]);width_scale=[]
 for j in range(1,k+1):
  t=j/(k+1);center=cubic(cp,t);d=derivative(cp,t);dd=second(cp,t);n=np.linalg.norm(d[:2]);ang=np.arctan2(d[0],-d[1]);weight=min(1.,t/.34);blend=weight*weight*(3-2*weight);ang*=blend if code in ('R2','R4') else 1.;cos=np.cos(ang);sin=np.sin(ang);R=np.array([[cos,-sin,0],[sin,cos,0],[0,0,1.]])
  orig=r[anchor+j]-C[anchor+j];radius=n**3/max(abs(d[0]*dd[1]-d[1]*dd[0]),1e-9);w=max(np.linalg.norm(orig[:,:2],axis=1).max(),1e-9);scale=min(1.,.62*radius/w);width_scale.append(float(scale));orig=orig*scale
  # Actual thin crescents kept, rotated around Z to follow the curved local
  # tangent instead of stacking horizontal cuts at a returning terminal tip.
  r[anchor+j]=center+orig@R.T
 v[-1]=p3;m['P']=v.tolist();m['tip']=p3.tolist();rec={'name':m['name'],'f599_terminal_control_px':controls[code],'bezier_control_m':cp.tolist(),'original_tip_m':oldtip.tolist(),'new_tip_m':p3.tolist(),'unchanged_earlier_ring_count':anchor+1,'terminal_ring_count':k,'width_scale_curvature_guard':width_scale,'root_exact':True};ar[m['name']]['tip_m']=p3.tolist();ar[m['name']]['source_terminal_curve']=rec;records.append(rec)
q['schema']='willow-segmented-groom.v30';q['design']+=' Actual source-observed rear terminal curl dips and lifted tips, existing ring budget unchanged, cubic tip centerline with physically rotated crescent sections and curvature-width guard.';a['source']=q['design'];out=D/'groom-G30.json';out.write_text(json.dumps(q,separators=(',',':'))+'\n');(D/'groom-G30-authoring.json').write_text(json.dumps(a,indent=2)+'\n');(D/'G30-terminal-tip-receipt.json').write_text(json.dumps({'input':hashlib.sha256((D/'groom-G28.json').read_bytes()).hexdigest(),'output':hashlib.sha256(out.read_bytes()).hexdigest(),'source_frame':599,'tips':records,'note':'Explicit actual source terminal guide interpretation, not exact calibrated truth. Exact subsequent audit and visual comparison required.'},indent=2)+'\n');print('actual five curls',[(r['name'],min(r['width_scale_curvature_guard']))for r in records])
