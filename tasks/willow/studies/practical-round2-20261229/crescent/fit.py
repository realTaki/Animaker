"""One actual asymmetric source width solve; fixed guide, physical section transverse axis, no new vertices."""
from pathlib import Path
import copy,json,sys,hashlib,time,struct
from collections import Counter
import numpy as np
from scipy.interpolate import PchipInterpolator
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (D/'crescent/prereg.sha256').read_text().splitlines():h,p=line.split('  ',1);assert sha(D/p)==h,p
plan=json.load(open(D/'crescent/plan.json'));base=D/'outer-order/willow-v8.glb';assert sha(base)==plan['baseline']
assert sha(D/'crescent/source-boundaries.json')==plan['source_boundary_table_sha256']
assert sha(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json'))==plan['source_curve_table_sha256']
start=time.monotonic();m=PosedGLB(base);doc=copy.deepcopy(m.doc);blob=bytearray(m.file.bin);name=plan['native_name'];ni,k,p=next((i,j,p)for i,j,n,p in m.surfaces()if n==name)
P=m.array(p['attributes']['POSITION']);N=m.array(p['attributes']['NORMAL']);F=m.triangles(name,p)
assert P.shape==(98,3)and F.shape==(192,3)
actual=next(x.points for x in m.parts()if x.name==name)
t=np.asarray(next(x for x in json.load(open(D/'run/new-hair-meshes-v5b.json'))if x['name']=='Cheek curl | viewer-right flared hook')['railStations'])
R=P[:len(t)*8].reshape(-1,8,3);Rp=actual[:len(t)*8].reshape(-1,8,3)
Gp=Rp[:,2].copy();Gp[-1]=(Rp[-1,0]+Rp[-1,4])/2
T=np.gradient(Gp,t,axis=0);T/=np.linalg.norm(T,axis=1,keepdims=True)
measure=json.load(open(D/'crescent/measured-training.json'))['measurements'];profiles={};rows=[]
for r in measure:
 i=r['station_index'];assert i in [6,7,8,9,10];E=np.asarray(r['basis_lower_and_optical'])[:,0];assert abs(E@T[i])<1e-10
 q=Rp[i,2];s={}
 for kind,index,j,sign in [('upper',0,4,-1),('lower',1,0,1)]:
  old=float((Rp[i,j]-q)@E);A=[x for x in r['rows']if x[kind]is not None and x['role']=='fit'];assert len(A)>=4
  a=np.asarray([x['A'][0]for x in A]);y=np.asarray([x[kind]['distance_px']for x in A]);o=np.asarray([x['current_rails_signed_px'][index]for x in A]);b=o-a*old
  w=float(a@(y-b)/(a@a));d=a*w+b-y
  rms=float(np.sqrt(np.mean(d*d)));mx=float(abs(d).max());good=bool(rms<=3.5 and mx<=5 and (a>=1000).sum()>=4 and w*sign>0 and abs(w)<=.030 and len(A)==5)
  if i in (7,8,9):assert good,(i,kind,rms,mx)
  if i==6:c=.5*(w+old);scope='partial rootward transition'
  elif i==10 and kind=='lower':c=None;scope='not identifiable near-tip ray; monotone PCHIP fade'
  elif i==10:assert rms<=3.5 and mx<=5 and w*sign>0;c=w;scope='four-view upper support'
  else:c=w;scope='observed scalar LS'
  s[kind]={'old_signed_width_m':old,'conditional_ls_width_m':w,'source_supports':len(A),'training_ls_rms_px':rms,'training_ls_max_px':mx,'chosen_signed_width_m':c,'scope':scope}
 profiles[i]=(E,s)
# Near-tip lower polyline taper with no observed ray retuning.
v=Rp[-1,0]-Rp[-1,4];v-=T[-1]*(v@T[-1]);E=v/np.linalg.norm(v);terminal=float((Rp[-1,0]-Gp[-1])@E)
interp=PchipInterpolator([t[7],t[8],t[9],t[-1]],[profiles[i][1]['lower']['chosen_signed_width_m']for i in (7,8,9)]+[terminal])
profiles[10][1]['lower']['chosen_signed_width_m']=float(interp(t[10]))
assert profiles[9][1]['lower']['chosen_signed_width_m']>profiles[10][1]['lower']['chosen_signed_width_m']>terminal>0
Q=P.copy();fixed=np.ones(len(P),bool)
for i,(E,s) in profiles.items():
 rr=R[i];q=rr[2];w=(rr-q)@E
 a=s['lower']['chosen_signed_width_m']/w[0];b=s['upper']['chosen_signed_width_m']/w[4];assert a>0 and b>0 and np.all(np.isfinite([a,b]))
 # paired widths around immutable actual u=.5 guide, preserve pair thickness vectors.
 displacement=np.zeros((8,3),float)
 for j in (0,1,3,4):
  coef=w[j];new=coef*(a if coef>=0 else b);displacement[j]=(new-coef)*E
 displacement[7]=displacement[1];displacement[5]=displacement[3];displacement[6]=displacement[2]
 new=rr+displacement;assert np.array_equal(new[[2,6]],rr[[2,6]])
 assert np.max(np.abs(displacement@T[i]))<1e-9
 assert np.max(np.abs((new[[1,2,3]]-new[[7,6,5]])-(rr[[1,2,3]]-rr[[7,6,5]])))<1e-12
 widthnew=float((new[0]-new[4])@E);assert widthnew>0
 Q[i*8:(i+1)*8]=new;fixed[i*8:(i+1)*8]=np.all(new==rr,axis=1)
 rows.append({'native_station_index':i,'t':float(t[i]),'actual_original_physical_width_mm':float(np.linalg.norm(rr[0]-rr[4])*1000),'new_physical_width_mm':float(np.linalg.norm(new[0]-new[4])*1000),'width_axis':E.tolist(),'chosen':s,'max_width_shift_mm':float(np.linalg.norm(displacement,axis=1).max()*1000),'actual_pair_thickness_vectors_exact':True,'native_guide_and_back_ridge_exact':True,'source_hidden_thickness_not_estimated':True})
assert np.array_equal(P[fixed],Q[fixed]) and np.array_equal(P[:48],Q[:48])and np.array_equal(P[88:],Q[88:])
def normals(X):
 tri=X[F];A=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);v=np.linalg.norm(A,axis=1);assert v.min()>1e-12
 g=np.zeros_like(X)
 for j in range(3):np.add.at(g,F[:,j],A)
 return g/np.linalg.norm(g,axis=1,keepdims=True),v
g0,a0=normals(P);g1,a1=normals(Q);NN=N+g1-g0;NN/=np.linalg.norm(NN,axis=1,keepdims=True);NN[fixed]=N[fixed]
def append(d,kind,i):
 a=np.ascontiguousarray(d.astype('<f4'));r=a.tobytes();off=len(blob);assert off%4==0;blob.extend(r);blob.extend(b'\0'*(-len(blob)%4));vi=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(r),target=34962));a0=copy.deepcopy(doc['accessors'][i]);a0.pop('byteOffset',None);a0['bufferView']=vi
 if 'min'in a0 or kind=='POSITION':a0['min']=a.min(0).tolist()
 if 'max'in a0 or kind=='POSITION':a0['max']=a.max(0).tolist()
 idx=len(doc['accessors']);doc['accessors'].append(a0);return idx
b=doc['meshes'][doc['nodes'][ni]['mesh']]['primitives'][k];b['attributes']['POSITION']=append(Q,'POSITION',p['attributes']['POSITION']);b['attributes']['NORMAL']=append(NN,'NORMAL',p['attributes']['NORMAL'])
doc['buffers'][0]['byteLength']=len(blob);A=json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode();A+=b' '*(-len(A)%4);B=bytes(blob);out=D/'crescent/willow-v9.glb';out.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(A)+8+len(B))+struct.pack('<I4s',len(A),b'JSON')+A+struct.pack('<I4s',len(B),b'BIN\0')+B)
def vol(X):return float(np.einsum('ij,ij->i',X[F[:,0]],np.cross(X[F[:,1]],X[F[:,2]])).sum()/6)
E=Counter(tuple(sorted((int(a),int(b))))for q in F for a,b in zip(q,np.roll(q,-1)));W=Counter((int(a),int(b))for q in F for a,b in zip(q,np.roll(q,-1)))
proof={'candidate_sha256':sha(out),'baseline_sha256':sha(base),'changed_vertices':int((~fixed).sum()),'unchanged_vertices':int(fixed.sum()),'native_vertices':len(P),'native_faces':len(F),'source_train_width_profiles':rows,'exact_fixed_guide_and_back_ridge':True,'all_paired_thickness_vectors_exact_before_serializing':True,'terminal_ring_and_caps_exact':True,'positive_outward_closed':bool(vol(Q)>0 and all(c==2 for c in E.values())and all(W[a,b]==W[b,a]==1 for a,b in E)),'euler':len(P)-len(E)+len(F),'old_volume_m3':vol(P),'new_volume_m3':vol(Q),'min_triangle_area_twice_m2':float(a1.min()),'elapsed_seconds':time.monotonic()-start}
(D/'crescent/v9-build.json').write_text(json.dumps(proof,indent=2))
for r in rows:print(r['native_station_index'],r['t'],r['actual_original_physical_width_mm'],r['new_physical_width_mm'],r['chosen']['upper']['chosen_signed_width_m'],r['chosen']['lower']['chosen_signed_width_m'])
print(json.dumps({k:v for k,v in proof.items()if k!='source_train_width_profiles'},indent=2))
