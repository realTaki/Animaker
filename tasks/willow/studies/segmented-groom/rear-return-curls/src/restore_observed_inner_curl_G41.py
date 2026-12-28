"""One final coordinated lower layer repair on exact G40. G40 reconstructs
a real outer return curl but has too much missing actual source support
between R4 and R5. Restore only the observed inside rail, reconstruct the
independently visible inner pointed curl with the existing R4 ring budget.
Retain the real outer loop and central pointed tip. No global tessellation.
"""
from pathlib import Path
import json,hashlib,copy,numpy as np,sys
from scipy.interpolate import PchipInterpolator
D=Path(__file__).resolve().parent.parent/'dist';O=D.parent/'observations'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=json.loads((D/'groom-G40.json').read_text());a=json.loads((D/'groom-G40-authoring.json').read_text());assert sha(D/'groom-G40.json')=='3e1f183eeef0442adad815595c4f39e30a4788414805a9a083cef755e87e2a63'
parts={x['name'].split()[0]:x for x in q['meshes']};ar={x['name'].split()[0]:x for x in a['parts']}
U=np.array([-1,-.75,-.45,0,.45,.75,1,.75,.45,0,-.45,-.75]);OUT=np.arange(12)<=6
def rings(m):return np.asarray(m['P'],float)[1:-1].reshape(-1,12,3)
def xy(p):return np.stack([230-p[...,0]/.002,53+(1.789-p[...,1])/.002],-1)
def xyz(p,z):p=np.asarray(p);return np.stack([(230-p[...,0])*.002,1.789-(p[...,1]-53)*.002,np.broadcast_to(z,p.shape[:-1])],-1)
def unit(v):return v/max(1e-12,np.linalg.norm(v))
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
def rebuild(m,R,root,tip,name=None):
 V=np.vstack([root,np.asarray(R).reshape(-1,3),tip]);n=len(R);F=[]
 for j in range(12):F.append([0,1+(j+1)%12,1+j])
 for k in range(n-1):
  i=1+k*12;z=i+12
  for j in range(12):
   l=(j+1)%12;F.extend([[i+j,i+l,z+j],[i+l,z+l,z+j]])
 i=1+(n-1)*12
 for j in range(12):F.append([i+j,i+(j+1)%12,len(V)-1])
 F=np.asarray(F)
 if np.einsum('ij,ij->i',V[F[:,0]],np.cross(V[F[:,1]],V[F[:,2]])).sum()<0:F=F[:,::-1]
 c=np.asarray(m['C']);rc=c[1:-1].reshape(-1,12,3);C=PchipInterpolator(np.linspace(0,1,len(rc)),rc)(np.linspace(0,1,n))
 uv=np.vstack([[.5,0],np.array([[(u+1)/2,(i+1)/(n+1)]for i in range(n)for u in U]),[.5,1.]])
 return dict(m,name=m['name'] if name is None else name,P=V.tolist(),F=F.tolist(),C=np.vstack([c[0],C.reshape(-1,3),c[-1]]).tolist(),UV=uv.tolist(),root=np.asarray(root).tolist(),tip=np.asarray(tip).tolist(),rings=n)
def section(l,r):
 ch=r-l;u=unit(ch);pref=np.array([0,0,-1.]);n=unit(pref-u*np.dot(pref,u));mid=(l+r)/2;h=np.linalg.norm(ch)/2
 return np.asarray([mid+ch*(v/2)+n*(min(.012,.24*h)*max(0.,1-v*v)**1.25+(min(.003,.13*h)*max(0.,1-v*v)**.78 if front else -.0003*max(0.,1-v*v)*min(1.,h/.008))) for v,front in zip(U,OUT)])
# Actual G40 rear residual rows show missing source left support of
# main R5, independent of the small outer return. Adjust only inner rail
# below py305. Preserve the outer curve, apex and all upper positions.
changes=[]
for c,j,ys,targets in [
 ('R5',0,[300,310,320,335,345,355,365,374],[315,315,317,321,325,324,323,344]),
 ('R6',6,[289,300,315,330,340,352,365,376,390],[253,254,253,254,256,253,247,245,233])]:
 m=parts[c];P=np.asarray(m['P']);R=P[1:-1].reshape(-1,12,3);t=PchipInterpolator(ys,targets);logs=[]
 for i,r in enumerate(R):
  p=xy(r[j]); y=p[1]
  if not ys[0]<y<ys[-1]:continue
  target=float(t(y));
  # Inner R5 left x needs smaller value; R6 right x needs larger.
  d=target-p[0]
  if c=='R5':d=min(0.,d)
  else:d=max(0.,d)
  # 3.5 cm bounded local support, fades at the pre-existing boundary.
  d=float(np.clip(d,-17,17))*smooth((y-ys[0])/9)*smooth((ys[-1]-y)/9)
  if abs(d)<1e-8:continue
  weight=(1-U)/2 if j==0 else (1+U)/2
  R[i,:,0]-=.002*d*weight
  logs.append({'ring':i,'source_y_px':float(y),'added_inside_support_px':d})
 m['P']=P.tolist();ar[c]['actual_inner_support_correction']=logs;changes.append({'name':m['name'],'section_edits':logs})
# Reallocate 10 rings from R4's existing lower 24, preserving 30 exact
# common upper rings and the actual inner curl attachment at former ring38.
old=copy.deepcopy(parts['R4']);R=rings(old);keep=list(range(30))+[30,32,34,36,38,40,42,44,46,48,50,51,52,53];rootrow=keep.index(38)
new=rebuild(old,R[keep],old['root'],old['tip']);root=R[38,6].copy()
parts['R4'].update(new);ar['R4'].update({'V':len(new['P']),'T':len(new['F']),'retained_ring_indices':keep})
# Real observed distinct inner tapered wave, visible between the source
# R4 lower mass and R5 outer main at native f599 dimensions.
observed=np.array([
 [[293,291],[304,289]],
 [[299,302],[317,301]],
 [[303,315],[329,315]],
 [[301,326],[332,328]],
 [[305,339],[335,339]],
 [[316,348],[337,346]],
 [[324,356],[338,356]],
 [[323,365],[334,365]],
 [[320,374],[328,375]],
 [[317,379],[317,379]]],float)
P2=np.concatenate([np.broadcast_to(xy(root),(1,2,2)),observed])
# The depth path interpolates the original physically existing rear
# R5 inner layer over the same heights, with a bounded 16 mm offset
# behind its inside support. Root and source terminal preserve geometry.
baseline=next(m for m in json.loads((D/'groom-G30.json').read_text())['meshes']if m['name'].split()[0]=='R5');r=rings(baseline);px=xy(r[:,0]);keepz=np.r_[True,np.diff(px[:,1])>1e-4];fn=PchipInterpolator(px[keepz,1],r[keepz,0,2])
z=fn(np.clip(P2[...,1],px[keepz,1].min(),px[keepz,1].max()))
t=np.linspace(0,1,len(z));z-=.016*smooth(t/.22)[:,None]*(1-.40*smooth((t-.73)/.27))[:,None]
K=xyz(P2,z);K[0]=root;K[-1]=K[-1].mean(0)
ctr=K.mean(1);t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctr,axis=0),axis=1))];t/=t[-1];f=PchipInterpolator(t,K,axis=0)
rr=[section(*f(v))for v in np.linspace(0,1,12)[1:-1]]
branch=rebuild(old,rr,root,K[-1,0],name='R4a left inner return curl');q['meshes'].append(branch)
arnew={'name':branch['name'],'family':branch['family'],'V':len(branch['P']),'T':len(branch['F']),'source_frame':599,'actual_paired_inner_rails_px':P2.tolist(),'root_m':root.tolist(),'tip_m':branch['tip'],'physical_attachment':{'parent_clump':new['name'],'retained_parent_ring':rootrow,'parent_vertex':6,'exact_root':root.tolist()},'source':'Actual observed missing inner return between R4 and R5; direct paired source boundaries; 10 rings reallocated from R4 lower 24, no additional triangles.'};a['parts'].append(arnew)
q['schema']='willow-segmented-groom.v41';q['design']+=' Source-observed local missing inside support in G40 and an independent inner return curled lower lock, reallocated existing R4 tail rings, exact crown and true parent attachment retained.';a['source']=q['design'];a['totalV']=sum(len(x['P'])for x in q['meshes']);a['totalT']=sum(len(x['F'])for x in q['meshes']);assert a['totalT']==18216
out=D/'groom-G41.json';out.write_text(json.dumps(q,separators=(',',':'))+'\n');(D/'groom-G41-authoring.json').write_text(json.dumps(a,indent=2)+'\n')
(D/'G41-inner-curl-receipt.json').write_text(json.dumps({'baseline':sha(D/'groom-G40.json'),'candidate':sha(out),'source_sha256':sha(O/'body-f599-crop.png'),'clumps':len(q['meshes']),'triangles':a['totalT'],'inner_support_changes':changes,'branch_control_m':K.tolist(),'branch_parent':arnew,'unchanged_crown':True,'caveat':'Actual residual-guided source fit, not independent true yaw/depth.'},indent=2)+'\n')
print('G41',sha(out),a['totalV'],a['totalT'],changes,'R4a',root)
