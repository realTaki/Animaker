"""Original Willow rear curl boundary reconstruction, from actual f599.
The two dark outer curves in the real source show a main lock and a thin
independent return curl. Replace the broad R5 terminal with two editable
closed crescent sheets, spending the same total longitudinal ring budget.
Reconstruct the central R6 pointed terminal from paired observed rails too.
No whole scalp/cap, no raw third-party mesh, fixed original upper geometry.
"""
from pathlib import Path
import copy,json,hashlib,numpy as np
from scipy.interpolate import PchipInterpolator
D=Path(__file__).resolve().parent.parent/'dist'; O=D.parent/'observations'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=json.loads((D/'groom-G30.json').read_text());author=json.loads((D/'groom-G30-authoring.json').read_text())
assert sha(D/'groom-G30.json')=='dcce2fe08a6ff872350860a24c8b49ac77eaf3c1e6226d4a266a3173f1067d44'
parts={m['name'].split()[0]:m for m in q['meshes']}; ar={m['name'].split()[0]:m for m in author['parts']}
U=np.array([-1,-.75,-.45,0,.45,.75,1,.75,.45,0,-.45,-.75])
OUT=np.arange(12)<=6
def xy(p):
 p=np.asarray(p);return np.stack([230-p[...,0]/.002,53+(1.789-p[...,1])/.002],-1)
def xyz(p,z):
 p=np.asarray(p);return np.stack([(230-p[...,0])*.002,1.789-(p[...,1]-53)*.002,np.broadcast_to(z,p.shape[:-1])],-1)
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
def unit(x):return x/max(1e-12,np.linalg.norm(x))
def rings(m):return np.asarray(m['P'],float)[1:-1].reshape(-1,12,3)
# Coordinates directly observed on f599 crop at native 460x530. Pair stations
# represent two longitudinal source boundaries; not forced to identical y.
# Endpoints intentionally follow the actual lower exterior curl, not a
# straight broad sheet terminated at an average horizontal row.
main_controls=[
 [[320,287],[350,288]],
 [[315,302],[347,302]],
 [[321,314],[352,312]],
 [[331,327],[357,328]],
 [[335,339],[354,341]],
 [[333,351],[346,349]],
 [[332,363],[344,361]],
 [[340,374],[351,370]],
 [[352,379],[358,372]],
 [[366,372],[366,372]]]
central_controls=[
 [[207,287],[253,287]],
 [[217,301],[250,302]],
 [[228,316],[246,319]],
 [[231,327],[245,332]],
 [[229,340],[243,344]],
 [[224,354],[243,357]],
 [[216,370],[245,374]],
 [[214,385],[234,389]],
 [[220,400],[231,398]],
 [[238,409],[238,409]]]
# Actual slender return around outer lower exposed negative space: narrow
# edges and separate upward taper; exact root is taken from the new main.
loop_controls=[
 [[351,311],[355,307]],
 [[359,318],[365,315]],
 [[363,327],[373,325]],
 [[364,336],[372,337]],
 [[360,344],[368,346]],
 [[355,349],[361,351]],
 [[351,352],[351,352]]]
records=[]
def old_depth(m,pts):
 """Reuse existing calibrated-to-source side-depth field, never inferred GT.
 Smoothed edge z values by projected fractional width in baseline section.
 Depth interpolation only (no flattening into a camera-dependent mesh)."""
 r=rings(m);edges=r[:,[0,6]];uv=xy(edges);y=uv[:,:,1].mean(1)
 # strictly increasing until terminal sweep turns; stable native parameter.
 keep=np.r_[True,np.diff(y)>1e-4];y=y[keep];uv=uv[keep];edges=edges[keep]
 xz=PchipInterpolator(y,np.stack([uv[:,:,0],edges[:,:,2]],-1),axis=0,extrapolate=False)
 p=np.asarray(pts);v=xz(np.clip(p[...,1],y[0],y[-1]));r=(p[...,0]-v[...,0,0])/np.maximum(v[...,1,0]-v[...,0,0],1e-3)
 return v[...,0,1]+np.clip(r,0,1)*(v[...,1,1]-v[...,0,1])
def make_section(left,right,vel,outer_scale=1,frame_mix=.0,radius=None):
 ch=right-left;mid=(left+right)/2
 # At true returning curled tips, section direction must not be almost
 # longitudinal or change normal sign because its XY rail y reverses.
 # Project progressively into the plane orthogonal to the continuous
 # terminal tangent and respect local bend radius (source pair remains
 # the constraining approximate width, but does not force a folded frame).
 t=unit(vel);proj=ch-t*np.dot(ch,t)
 if np.linalg.norm(proj)>1e-9:ch=(1-frame_mix)*ch+frame_mix*proj
 h=np.linalg.norm(ch)/2
 if radius is not None and h>max(.0007,.52*radius):
  ch*=max(.0007,.52*radius)/h;h=np.linalg.norm(ch)/2
 u=unit(ch);pref=np.array([0.,0.,-1.]);n=unit(pref-u*np.dot(pref,u))
 # Preferred stable outward radial vector avoids the one-frame twisted
 # facet seen in G38; actual thin crescent rather than camera-facing strip.
 if np.linalg.norm(n)<1e-8:n=unit(np.cross(t,u))
 # An outward bowed cross-section but not a circular fat rod. Near the
 # elongated outer blade the preferred normal is front/back, actual width
 # includes the source side-depth sweep inherited above.
 dep=min(.014,.24*h)*outer_scale;th=min(.0034,.14*h)*outer_scale
 rr=[]
 for u,front in zip(U,OUT):
  arc=max(0.,1-u*u);bow=dep*arc**1.28
  rr.append(mid+ch*(u/2)+n*(bow+(th*arc**.78 if front else -.0004*arc*min(1.,h/.008))))
 return np.asarray(rr)
def terminal(m,anchor,controls,newcount,scale=1.):
 start=anchor[[0,6]];P=np.asarray(controls,float);P=np.concatenate([xy(start)[None],P])
 Z=old_depth(m,P)
 if m['name'].startswith('R5 '):
  # Keep the broad outer side-depth span at the attach station, then
  # taper the physical depth spread with observed width and continuous
  # arc parameter. Using edge-by-edge y lookups at a return curl had
  # caused an abrupt depth chord twist despite correct source XY.
  center=P.mean(1);zc=old_depth(m,center);frac=np.linspace(0,1,len(P))
  span=np.linalg.norm(P[:,1]-P[:,0],axis=1)*.002
  ratio=(start[1,2]-start[0,2])/max(span[0],1e-6)
  ratio=ratio*(1-smooth((frac-.38)/.62))+.20*smooth((frac-.38)/.62)
  Z=np.c_[zc-.5*span*ratio,zc+.5*span*ratio]
 K=xyz(P,Z);K[0]=start
 # A distinct physical apex; preserve original side-profile terminal depth.
 K[-1]=xyz(P[-1],np.asarray(m['tip'])[2])
 c=K.mean(1);dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))];dist/=dist[-1]
 fn=PchipInterpolator(dist,K,axis=0)
 centers=PchipInterpolator(dist,c,axis=0)
 out=[]
 for t in np.linspace(0,1,newcount+2)[1:-1]:
  a,b=fn(t);vel=centers(t,1);acc=centers(t,2);rad=np.linalg.norm(vel)**3/max(np.linalg.norm(np.cross(vel,acc)),1e-12)
  turn=smooth((t-.57)/.35) if m['name'].startswith('R5 ') else .0
  r=make_section(a,b,vel,scale,turn,rad if turn>.12 else None)
  out.append(r)
 return out,K[-1,0],K
def emit(m,rows,tip,name=None,root=None):
 r=np.asarray(rows);root=np.asarray(m['root'] if root is None else root);tip=np.asarray(tip)
 v=np.vstack([root,r.reshape(-1,3),tip]);n=len(rows);F=[]
 for j in range(12):F.append([0,1+(j+1)%12,1+j])
 for k in range(n-1):
  a=1+k*12;b=a+12
  for j in range(12):
   i=(j+1)%12;F.extend([[a+j,a+i,b+j],[a+i,b+i,b+j]])
 a=1+(n-1)*12
 for j in range(12):F.append([a+j,a+(j+1)%12,len(v)-1])
 f=np.asarray(F,int)
 if np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()<0:f=f[:,::-1].copy()
 assert np.min(np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1))>1e-12
 # Maintain each semantic blade's own UV chart and palette (same source
 # material family); source pigment shader regenerated deterministically.
 old=np.asarray(m['C'],float);nc=m['rings'];oldring=old[1:-1].reshape(-1,12,3);color=PchipInterpolator(np.linspace(0,1,nc),oldring,axis=0)(np.linspace(0,1,n))
 uv=np.vstack([[.5,0.],np.array([[(u+1)/2,(i+1)/(n+1)]for i in range(n)for u in U]),[.5,1.]])
 return dict(m,name=m['name'] if name is None else name,P=v.tolist(),F=f.tolist(),C=np.vstack([old[0],color.reshape(-1,3),old[-1]]).tolist(),UV=uv.tolist(),root=root.tolist(),tip=tip.tolist(),rings=n)
# Reallocate only the long tail of one blade. Preserve 30 shared crown rows
# exactly and five sampled existing post-shared rows. Main46 + curl8 =54
# old ring budget; one added independent semantic clump, no face increase.
old=copy.deepcopy(parts['R5']);R=rings(old);kept=list(range(30))+[30,32,34,36,38];prior=R[kept]
tail,tip,K=terminal(old,prior[-1],main_controls,46-len(prior))
main=emit(old,list(prior)+tail,tip);row=rings(main);y=xy(row[:,6])[:,1];rootix=int(np.argmin(abs(y-307)));root=row[rootix,6].copy()
assert rootix>=len(prior)
# Secondary root is exact main edge vertex. Interpolate actual observed
# paired rails and outer depth trajectory. Use actual original source side
# depths within the existing range; the visible loop's terminal is more
# anterior than the broad rear sheet's center.
P=np.concatenate([np.broadcast_to(xy(root),(1,2,2)),np.asarray(loop_controls,float)])
Z=old_depth(old,P);Kloop=xyz(P,Z);Kloop[0]=root
Kloop[-1]=xyz(P[-1],float(old_depth(old,P[-1]).mean()))
c=Kloop.mean(1);d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))];d/=d[-1];fn=PchipInterpolator(d,Kloop,axis=0);cs=PchipInterpolator(d,c,axis=0)
rr=[]
for t in np.linspace(0,1,10)[1:-1]:
 a,b=fn(t);rr.append(make_section(a,b,cs(t,1),.85))
loop=emit(old,rr,Kloop[-1,0],name='R5a left outer return curl',root=root)
assert main['rings']+loop['rings']==old['rings']
# Loop is appended (preserve stable indices/material alternation for all 27
# existing clumps). Root and original crown support explicitly exact.
parts['R5'].update(main);q['meshes'].append(loop)
ar['R5'].update({'V':len(main['P']),'T':len(main['F']),'tip_m':main['tip'],'paired_terminal_rails_px':np.concatenate([xy(prior[-1,[0,6]])[None],np.asarray(main_controls)]).tolist(),'rings_reallocation':'46 main, 8 independent return curl; 54 previous'})
author['parts'].append({'name':loop['name'],'family':loop['family'],'V':len(loop['P']),'T':len(loop['F']),'tip_m':loop['tip'],'root_m':loop['root'],'source_frame':599,'physical_attachment':{'parent_clump':main['name'],'parent_ring_index':rootix,'parent_vertex':6,'exact_root_m':root.tolist()},'paired_terminal_rails_px':P.tolist(),'source':'Original real visible source outer return curl; independent closed narrow crescent, same parent ring budget.'})
records.append({'clump':main['name'],'unchanged_shared_ring_count':30,'kept_original_ring_indices':kept,'original_rings':old['rings'],'main_rings':main['rings'],'return_rings':loop['rings'],'main_control_xyz':K.tolist(),'return_control_xyz':Kloop.tolist(),'root_exact_parent_vertex':True})
# Central lower S terminal: same topology, no new clump, retained physical
# start and first 15 rings; visible twin source edges replace the oversized
# flat late leaf plank. Keep same number of source-authored degrees of freedom.
old=copy.deepcopy(parts['R6']);R=rings(old);kept=R[:15];tail,tip,K=terminal(old,kept[-1],central_controls,old['rings']-len(kept),.92)
m=emit(old,list(kept)+tail,tip)
assert m['F']==old['F'] and m['rings']==old['rings']
m['C']=old['C'];m['UV']=old['UV'];parts['R6'].update(m)
ar['R6']['tip_m']=m['tip'];ar['R6']['paired_terminal_rails_px']=np.concatenate([xy(kept[-1,[0,6]])[None],np.asarray(central_controls)]).tolist()
records.append({'clump':m['name'],'unchanged_rings':15,'original_and_new_rings':m['rings'],'control_xyz':K.tolist()})
q['schema']='willow-segmented-groom.v39';q['design']+=' Two independently closed paired-boundary rear terminal crescent sheets reconstruct the actual f599 split in the outer return curl; reallocated original R5 ring budget. Actual R6 narrowing by independent paired edges; continuously taper returning tip depth span and bound tangent-frame curvature. Original side depth support and crown retained.'
author['source']=q['design'];author['totalV']=sum(len(m['P'])for m in q['meshes']);author['totalT']=sum(len(m['F'])for m in q['meshes']);assert author['totalT']==18216
out=D/'groom-G39.json';out.write_text(json.dumps(q,separators=(',',':'))+'\n');(D/'groom-G39-authoring.json').write_text(json.dumps(author,indent=2)+'\n')
rec={'baseline_sha256':sha(D/'groom-G30.json'),'candidate_sha256':sha(out),'actual_reference_sha256':sha(O/'body-f599-crop.png'),'reference_frame':599,'same_triangle_budget':18216,'clumps':28,'records':records,'caveat':'Observed rear source hand-traced two edges and split curl; existing independent side-depth scaffold, nominal yaw not ground truth. Actual collision/coverage/render acceptance follows.'}
(D/'G39-source-curl-reconstruction-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
print('G39',rec['candidate_sha256'],author['totalV'],author['totalT'],rootix,root,loop['tip'])
