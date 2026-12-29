"""One V10 coordinate-only two owner measured terminal adaptation. Source-only train.
Native source gauge, no hidden truth. Existing profile camber is retained/plausibly scaled.
"""
from pathlib import Path
import sys,hashlib,json,copy,struct,time
from collections import Counter
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize,LinearConstraint
from scipy.ndimage import binary_erosion
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster
from strict_crossing_gate import exact,cross_exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();st=time.monotonic()
for row in (D/'ear-group/prereg.sha256').read_text().splitlines():h,p=row.split('  ',1);assert sha(D/p)==h,p
plan=json.load(open(D/'ear-group/plan.json'));source=json.load(open(D/'ear-group/observations.json'));qual=json.load(open(D/'ear-group/qualified-training-observations.json'));ct=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')))
assert sha(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json'))=='3ed7a1be121374d8789760828189e9619e624f1e240e54e60bc39d7f13712c12';assert all(sha((__import__('os').environ['ANIMAKE_WILLOW_TIP_WORK']+f'/f{f}.png'))==r['sha256']for f,r in ct['original_frame_roster'].items())
old=D/'crescent/willow-v9.glb';assert sha(old)==plan['baseline_sha256'];m=PosedGLB(old);parts=list(m.parts());native={p.name:p for p in parts};doc=copy.deepcopy(m.doc);blob=bytearray(m.file.bin)
U=np.array([0,.18,.5,.82,1,.82,.5,.18]);name={k:v['native']for k,v in plan['owners'].items()};head=native['head/0'];Htri=head.points[head.triangles];proj=Htri[:,:,[1,2]];Hlo=proj.min(1);Hhi=proj.max(1);HA=proj[:,0];HE=proj[:,1]-HA;HF=proj[:,2]-HA;Hden=HE[:,0]*HF[:,1]-HE[:,1]*HF[:,0]
def hx(p):
 q=np.asarray(p)[[1,2]];ids=np.where((Hlo<=q).all(1)&(Hhi>=q).all(1)&(abs(Hden)>1e-16))[0];d=q-HA[ids];e=HE[ids];f=HF[ids];u=(d[:,0]*f[:,1]-d[:,1]*f[:,0])/Hden[ids];v=(e[:,0]*d[:,1]-e[:,1]*d[:,0])/Hden[ids];good=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)
 if not good.any():return None
 tri=Htri[ids[good],:,0];u,v=u[good],v[good];return float((tri[:,0]+u*(tri[:,1]-tri[:,0])+v*(tri[:,2]-tri[:,0])).max())
def sguard(p,margin=.0017):
 h=hx(p);return 0. if h is None else max(0,h+margin-p[0])
Q={};O={};NN={};F={};raw={};fixed={};details={};root={};poseparts={}
for k,n in name.items():
 spec=plan['owners'][k];ni,j,p=next((i,j,p)for i,j,v,p in m.surfaces()if v==n);P=m.array(p['attributes']['POSITION']);N=m.array(p['attributes']['NORMAL']);f=m.triangles(n,p);assert np.max(abs(P-native[n].points))<2e-8
 rings=P[:-2].reshape(-1,8,3);r=len(rings);i0=spec['fixed_through_ring'];root[k]=i0;tip=np.array(qual[k]['source_tip_m']);assert np.allclose(rings[:,:,1],rings[:,0,1,None],atol=1e-9)
 # Both source silhouettes have same gauge-Y and monotonically ordered physical x. Exact root witness and one pre-root anchor.
 Rails={};controls={}
 rs=qual[k]['section_projections'];ds=spec['qualified_delta_mm'];rs=[row for row in rs if row['delta_mm']in ds];assert len(rs)==len(ds)
 E=np.array(rs[0]['rails']['right']['point_m'])-np.array(rs[0]['rails']['left']['point_m']);E/=np.linalg.norm(E);assert E[0]>0
 widthtip=spec['terminal_width_mm']/1000
 for side,jj,sign in [('left',0,-1),('right',4,1)]:
  C=[tip+sign*E*widthtip/2];support=[]
  for row in rs:
   a=row['rails'][side];assert a['admit'];q=np.array(a['point_m']);g=sguard(q);assert g<=.0025;q[0]+=g;C.append(q);support.append({'delta_mm':row['delta_mm'],'source_conditional_m':a['point_m'],'guard_x_mm':g*1000,'control_m':q.tolist(),'rms_px':a['RMS_px']})
  C.extend([rings[i0,jj].copy(),rings[i0-1,jj].copy()]);C=np.array(C);assert np.all(np.diff(C[:,1])>0)
  Rails[side]=PchipInterpolator(C[:,1],C[:,[0,2]],axis=0);controls[side]=support
 # Adaptive equal topology rings: broad keeps original distal distribution, spike explicitly redistributes five rings by source measured section heights.
 yy=rings[:,0,1].copy()
 if k=='broad':
  u=(yy[i0+1:]-yy[-1])/(yy[i0]-yy[-1]);yy[i0+1:]=tip[1]+u*(yy[i0]-tip[1])
 else:yy[i0+1:]=tip[1]+np.array(spec['ring_source_delta_mm'])/1000
 assert np.all(np.diff(yy)<0)and abs(yy[-1]-tip[1])<1e-12
 q=P.copy();ringrec=[]
 for i,y in enumerate(yy):
  if i<=i0:continue
  left=np.r_[Rails['left'](y)[0],y,Rails['left'](y)[1]];right=np.r_[Rails['right'](y)[0],y,Rails['right'](y)[1]]
  E0=rings[i,4]-rings[i,0];E1=right-left;assert E1[0]>1e-6 and np.linalg.norm(E1)>1e-5
  d=rings[i]-(rings[i,0]+U[:,None]*E0);scale=min(1.,np.linalg.norm(E1)/np.linalg.norm(E0));new=left+U[:,None]*E1+d*scale
  g=max(sguard(p)for p in new);limit=.0025 if y<=tip[1]+ds[-1]/1000+1e-10 else .008;assert g<=limit,(k,i,g,limit);new[:,0]+=g
  assert np.max(np.abs(new[:,1]-y))<1e-9 and np.all(np.isfinite(new));q[i*8:i*8+8]=new
  ringrec.append({'ring':i,'y_m':float(y),'new_left_m':new[0].tolist(),'new_right_m':new[4].tolist(),'old_width_mm':float(np.linalg.norm(E0)*1000),'new_width_mm':float(np.linalg.norm(E1)*1000),'old_physical_profile_preserved_scaled_by':float(scale),'additional_head_guard_x_mm':g*1000})
 # Terminal cap center tracks same exact new ring mean plus proportional old cap offset; root cap byte-identical.
 d0=P[-1]-rings[-1].mean(0);q[-1]=q[-10:-2].mean(0)+d0*ringrec[-1]['old_physical_profile_preserved_scaled_by'];q[-1,1]=tip[1]
 fx=np.r_[np.repeat(np.arange(r)<=i0,8),True,False];assert np.array_equal(q[fx],P[fx]);fixed[k]=fx;Q[k]=q;O[k]=P;NN[k]=N;F[k]=f;raw[k]=(ni,j,p)
 details[k]={'source_name':n,'controls':controls,'rows':ringrec,'actual_old_tip_m':((rings[-1,0]+rings[-1,4])/2).tolist(),'nominal_target_tip_m':tip.tolist(),'native_root_fixed_rows':i0+1,'new_vertex_count':len(P),'triangles':len(f)}
 print(k,'rows',[(v['ring'],round(v['y_m']*1000,2),round(v['new_width_mm'],2),round(v['additional_head_guard_x_mm'],3))for v in ringrec], flush=True)
# Joint visible order: actual raster, source-certified expected owner only in interior of identified distal mask.
frames=plan['training'];dims={};var=[]
for k in name:
 for i in range(root[k]+1,(len(Q[k])-2)//8):
  for ax in (0,2):dims[k,i,ax]=len(var);var.append((k,i,ax))
def cam(f):
 v=ct['cameras'][str(f)];return Camera(v['target_m'],v['picture_height_m'],v['yaw_deg'],v['pitch_deg'],size=(v['pixels'][1],v['pixels'][0]))
def mask(f,k,c):
 obs=source['frames'][str(f)][k];z=np.zeros(c.size,bool)
 if obs is None:return z
 im=Image.new('1',(c.size[1],c.size[0]));ImageDraw.Draw(im).polygon([tuple(x)for x in obs['left']+list(reversed(obs['right']))],fill=1);z=np.array(im,bool);tip=np.asarray(qual[k]['source_tip_m']);top=tip.copy();top[1]+=plan['owners'][k]['qualified_delta_mm'][-1]/1000
 yy=np.arange(c.size[0])[:,None]+.5;return z&(yy>=c(top[None])[0,1])&(yy<=c(tip[None])[0,1]+3)
def depthrow(k,tri,bary,c):
 row=np.zeros(len(var));r=(len(Q[k])-2)//8
 for ix,w in zip(F[k][tri],bary):
  if ix==len(Q[k])-2:continue
  i=r-1 if ix==len(Q[k])-1 else ix//8
  for ax in (0,2):
   if (k,i,ax)in dims:row[dims[k,i,ax]]+=w*c.axes[2,ax]*.001 # variable mm
 return row
constraints=[];summary=[]
fixedparts=[p for p in parts if p.name not in name.values()];FP,FF,FO=join(fixedparts);fixednames=[p.name for p in fixedparts]
for f in frames:
 c=cam(f);rend={k:raster(c(Q[k]),F[k],c.size,not native[name[k]].two_sided) for k in name};fs,fb,fn=raster(c(FP),FF,c.size,np.array([not x.two_sided for x in fixedparts])[FO]);ss={k:binary_erosion(mask(f,k,c),iterations=2)for k in name};row={'frame':f,'source_expected_owner':{}}
 for k,other in [('broad','spike'),('spike','broad')]:
  a,b,z=rend[k];a1,b1,z1=rend[other];expected=ss[k]&~ss[other];both=expected&(a>=0)&(a1>=0);violation=both&(z-z1<.0005)
  ys,xs=np.where(both&(np.indices(c.size)[0]%3==0)&(np.indices(c.size)[1]%3==0));n=0
  for y,x in zip(ys,xs):
   Drow=depthrow(k,int(a[y,x]),b[y,x],c)-depthrow(other,int(a1[y,x]),b1[y,x],c);gap=float(z[y,x]-z1[y,x]);constraints.append((Drow,.0005-gap));n+=1
  blockers=expected&(a>=0)&(fs>=0)&(fn-z>.00025);counter=Counter(fixednames[FO[fs[y,x]]]for y,x in zip(*np.where(blockers)))
  row['source_expected_owner'][k]={'interior_px':int(expected.sum()),'both_selected_shells':int(both.sum()),'wrong_or_under_margin':int(violation.sum()),'pair_constraint_samples':n,'fixed_blocker_counts':dict(counter)}
 summary.append(row)
# 2 mm per-ring smooth translation, only target pair. Keep zero if no actual pair-order constraints violated.
z=np.zeros(len(var));status='no pair depth violation requiring adjustment';resinfo={}
if any(rhs>1e-9 for _,rhs in constraints):
 A=np.stack([a for a,b in constraints]);b=np.array([b for a,b in constraints]);smooth=[]
 for k in name:
  for i in range(root[k]+2,(len(Q[k])-2)//8):
   for ax in (0,2):
    v=np.zeros(len(var));v[dims[k,i,ax]]=1;v[dims[k,i-1,ax]]=-1;smooth.append(v)
 S=np.asarray(smooth);M=np.eye(len(var))+.5*S.T@S;bounds=[(0,2)if k=='spike'and ax==0 else(-2,2)for k,i,ax in var]
 rr=minimize(lambda x:float(x@M@x),z,jac=lambda x:2*M@x,method='SLSQP',bounds=bounds,constraints=[LinearConstraint(A,b,np.inf)],options={'maxiter':100,'ftol':1e-10});resinfo={'success':bool(rr.success),'message':str(rr.message),'minimum_margin_m':float((A@rr.x-b).min())}
 if rr.success and (A@rr.x-b).min()>-1e-7:z=rr.x;status='one joint order solve applied from actual native pair rays; exact reraster required'
 else:status='joint bounded order infeasible; candidate retains source sectional pre-solve for diagnostic rejection as appropriate'
for k,i,ax in var:
 d=float(z[dims[k,i,ax]])*.001;Q[k][i*8:i*8+8,ax]+=d
 if i==(len(Q[k])-2)//8-1:Q[k][-1,ax]+=d
# Raw exact output. One candidate only; no held-dependent changes.
def norm(X,F):
 A=np.cross(X[F[:,1]]-X[F[:,0]],X[F[:,2]]-X[F[:,0]]);l=np.linalg.norm(A,axis=1);assert l.min()>1e-12
 g=np.zeros_like(X)
 for j in range(3):np.add.at(g,F[:,j],A)
 return g/np.linalg.norm(g,axis=1,keepdims=True),l
def append(a,kind,idx):
 a=np.ascontiguousarray(a.astype('<f4'));r=a.tobytes();off=len(blob);assert off%4==0;blob.extend(r);blob.extend(b'\0'*(-len(blob)%4));vi=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(r),target=34962));c=copy.deepcopy(doc['accessors'][idx]);c.pop('byteOffset',None);c['bufferView']=vi
 if 'min'in c or kind=='POSITION':c['min']=a.min(0).tolist()
 if 'max'in c or kind=='POSITION':c['max']=a.max(0).tolist()
 k=len(doc['accessors']);doc['accessors'].append(c);return k
for k,n in name.items():
 p=O[k];q=Q[k];N=NN[k];f=F[k];fx=fixed[k];assert np.array_equal(p[fx],q[fx]);g0,a0=norm(p,f);g1,a1=norm(q,f);v=N+g1-g0;v/=np.linalg.norm(v,axis=1,keepdims=True);v[fx]=N[fx]
 ni,j,prim=raw[k];dest=doc['meshes'][doc['nodes'][ni]['mesh']]['primitives'][j];dest['attributes']['POSITION']=append(q,'POSITION',prim['attributes']['POSITION']);dest['attributes']['NORMAL']=append(v,'NORMAL',prim['attributes']['NORMAL'])
 vol=lambda X:float(np.einsum('ij,ij->i',X[f[:,0]],np.cross(X[f[:,1]],X[f[:,2]])).sum()/6)
 edges=Counter(tuple(sorted((int(a),int(b))))for f0 in f for a,b in zip(f0,np.roll(f0,-1)));assert all(v==2 for v in edges.values())and vol(q)>0 and len(q)-len(edges)+len(f)==2
 details[k].update({'old_volume_m3':vol(p),'new_volume_m3':vol(q),'min_triangle_double_area':float(a1.min()),'fixed_vertices':int(fx.sum()),'joint_station_translation_mm':[[i,ax,float(z[dims[k,i,ax]])]for kk,i,ax in var if kk==k],'final_tip_m':((q[-10]+q[-6])/2).tolist()})
doc['buffers'][0]['byteLength']=len(blob);a=json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode();a+=b' '*(-len(a)%4);b=bytes(blob);out=D/'ear-group/willow-v10.glb';out.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(a)+8+len(b))+struct.pack('<I4s',len(a),b'JSON')+a+struct.pack('<I4s',len(b),b'BIN\0')+b)
r={'candidate_sha256':sha(out),'parent_sha256':sha(old),'owners':details,'source_joint_order_inputs':summary,'joint_order_status':status,'joint_constraint_count':len(constraints),'optimization_info':resinfo,'elapsed_s':time.monotonic()-st};(D/'ear-group/v10-build.json').write_text(json.dumps(r,indent=2));print('joint:',status,len(constraints),resinfo,'SHA',sha(out),'time',r['elapsed_s'],flush=True)
