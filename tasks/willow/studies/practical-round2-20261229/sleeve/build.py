"""Source-observed section profile + bounded Pilot-inspired crease functions on actual native sleeve chart."""
from pathlib import Path
import argparse,copy,hashlib,json,struct,sys,time
import numpy as np
from scipy.interpolate import PchipInterpolator
D=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(D/'frozen-kit/base/qa'));from posed_glb import PosedGLB
a=argparse.ArgumentParser();a.add_argument('--output',required=True);a.add_argument('--receipt',required=True);a.add_argument('--guard',default=None);arg=a.parse_args()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=json.load(open(D/'sleeve/plan.json'));src=D/'run/willow-r2-v5b.glb'
assert sha(src)==plan['baseline']
for line in (D/'sleeve/preregistered.sha256').read_text().splitlines():
 h,p=line.split('  ',1);assert sha(D/p)==h,p
guard=json.load(open(arg.guard)) if arg.guard else None
if guard:assert guard['source']==plan['baseline']
m=PosedGLB(src);doc=copy.deepcopy(m.doc);blob=bytearray(m.file.bin);t0=time.monotonic()
parts={n:(ni,k,p)for ni,k,n,p in m.surfaces()}
F=np.asarray(plan['front_rows'],float);S=np.asarray(plan['profile_rows'],float)
g=json.load(open(D/'preflight/source-gauge.json'))['body_sheet']['anchor_rows']
ppm0=(g[0][3]-g[0][4])/1.7;ppm2=(g[2][3]-g[2][4])/1.7
X=[PchipInterpolator(F[:,0],F[:,i])for i in range(1,5)]
Z=[PchipInterpolator(S[:,0],S[:,i])for i in range(1,3)]
def smooth(u):u=np.clip(u,0,1);return u*u*(3-2*u)
def scale(a,b,x):return a+(b-a)*x
def unit(x):return x/np.maximum(1e-20,np.linalg.norm(x,axis=-1,keepdims=True))
def append(data,which,i):
 data=np.ascontiguousarray(data.astype('<f4'));raw=data.tobytes();off=len(blob);assert off%4==0;blob.extend(raw)
 vi=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(raw),target=34962))
 out=copy.deepcopy(doc['accessors'][i]);out.pop('byteOffset',None);out['bufferView']=vi
 if 'min' in out or which=='POSITION':out['min']=data.min(0).tolist()
 if 'max' in out or which=='POSITION':out['max']=data.max(0).tolist()
 n=len(doc['accessors']);doc['accessors'].append(out);return n
def geonorm(P,F):
 tri=P[F];A=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);assert np.linalg.norm(A,axis=1).min()>1e-12
 N=np.zeros_like(P)
 for k in range(3):np.add.at(N,F[:,k],A)
 return unit(N)
def edit(n,Q,fixed):
 ni,k,p=parts[n];P=m.array(p['attributes']['POSITION']);N=m.array(p['attributes']['NORMAL']);FF=m.triangles(n,p)
 assert np.array_equal(P[fixed],Q[fixed]),n
 GN=geonorm(P,FF);GQ=geonorm(Q,FF)
 NN=unit(N+GQ-GN);NN[fixed]=N[fixed]
 Q=Q.astype('<f4');NN=NN.astype('<f4')
 assert np.isfinite(Q).all() and np.isfinite(NN).all()
 pr=doc['meshes'][doc['nodes'][ni]['mesh']]['primitives'][k]
 pr['attributes']['POSITION']=append(Q,'POSITION',p['attributes']['POSITION'])
 pr['attributes']['NORMAL']=append(NN,'NORMAL',p['attributes']['NORMAL'])
 return {'name':n,'max_movement_mm':float(np.linalg.norm(Q-P,axis=1).max()*1000),
         'fixed_vertices':int(fixed.sum()),'vertices_changed':int(np.count_nonzero(np.any(Q!=P,axis=1))),
         'triangle_count':int(len(FF))}
rows=[];edits=[];trace={}
for side,sgn in [('R',-1),('L',1)]:
 n=f'coat sleeve {side}/0';ni,k,p=parts[n];P=m.array(p['attributes']['POSITION']);U=m.array(p['attributes']['TEXCOORD_0']);assert P.shape==(320,3)
 outer=P[:144].reshape(8,18,3);inner=P[160:304].reshape(8,18,3)
 seam=P[144:160];seam_i=P[304:320];centers=np.r_[outer.mean(1),seam.mean(0)[None]]
 assert np.all(np.diff(centers[:,1])<0) and np.array_equal(U[:144],U[160:304])
 Q=P.copy();fixed=np.ones(len(P),bool);stats=[]
 for i,ring in enumerate(outer):
  c=centers[i];t=float((centers[0,1]-c[1])/(centers[0,1]-centers[-1,1]));source_y=scale(F[0,0],F[-1,0],t);prof_y=scale(S[0,0],S[-1,0],t)
  gl=smooth(t/.20)*smooth((1-t)/.145)
  sx=np.asarray([x(source_y)for x in X]);zz=np.asarray([z(prof_y)for z in Z])
  rr=sgn*(ring[:,0]-c[0]);rz=ring[:,2]-c[2]
  oldwidth=float(np.ptp(ring[:,0]));targetwidth=float((sx[1]-sx[0] if side=='R'else sx[3]-sx[2])/ppm0)
  dw=(targetwidth-oldwidth)*.84
  dout=float(np.clip(dw*.86,-.028,.034))
  din=float(np.clip(dw*.14,-.012,.002))
  # Inward side is shielded from torso/sheath; reserve baseline inward clearance.
  zlo=float((zz[0]-g[2][2])/ppm2);zhi=float((zz[1]-g[2][2])/ppm2)
  dp=float(np.clip((ring[:,2].min()-zlo)*.72,-.018,.045));df=float(np.clip((zhi-ring[:,2].max())*.72,-.015,.020))
  wx=np.where(rr>=0,rr/max(rr.max(),1e-8),rr/max(-rr.min(),1e-8))
  wz=np.where(rz>=0,rz/max(rz.max(),1e-8),rz/max(-rz.min(),1e-8))
  theta=np.arctan2(wz,wx);angle=np.degrees(theta)
  radial=unit(np.c_[wx,np.zeros(18),wz])
  # Tilt is measured from this native ring, not from a new cylinder/arm skeleton.
  ytilt=np.linalg.lstsq(np.c_[ring[:,0]-c[0],ring[:,2]-c[2],np.ones(18)],ring[:,1]-c[1],rcond=None)[0]
  dx=sgn*np.where(wx>=0,wx*dout,wx*din)*gl
  dz=np.where(wz>=0,wz*df,wz*dp)*gl
  csum=np.zeros(18,float)
  for crease in plan['reference_source_creases']:
   da=np.rad2deg(np.angle(np.exp(1j*(theta-np.deg2rad(crease['theta_deg'])))))
   q=(t-crease['t']-np.deg2rad(da)*crease['slope_t_per_rad'])/crease['width_t'];r=da/crease['theta_width_deg']
   csum+=crease['radial_m']*np.exp(-q*q-r*r)
  dx+=sgn*radial[:,0]*csum*gl;dz+=radial[:,2]*csum*gl
  droop=.008*smooth((t-.50)/.30)*gl*np.maximum(wx,0)
  if guard:
   # local angular sectors only, from actual first candidate witness groups.
   for item in guard['corrections']:
    if item['part']!=n:continue
    center=float(item['t']);angular=float(item['theta_deg']);sigma=float(item['sigma_t']);sigtheta=float(item['sigma_theta_deg'])
    dg=np.rad2deg(np.angle(np.exp(1j*(theta-np.deg2rad(angular)))))
    mask=np.exp(-((t-center)/sigma)**2-(dg/sigtheta)**2)*gl
    dx+=sgn*float(item['outward_delta_m'])*mask;dz+=float(item['anterior_delta_m'])*mask
  dy=ytilt[0]*dx+ytilt[1]*dz-droop
  move=np.c_[dx,dy,dz]
  if i==0:assert not np.any(move)
  else:
   first=18*i;Q[first:first+18]=ring+move;Q[160+first:160+first+18]=inner[i]+move;fixed[first:first+18]=False;fixed[160+first:160+first+18]=False
  nr=Q[i*18:(i+1)*18]
  stats.append({'native_row':i,'t':t,'source_front_y':float(source_y),'source_profile_y':float(prof_y),'source_x':sx.tolist(),'source_profile_x':zz.tolist(),'source_width_mm':targetwidth*1000,'old_width_mm':oldwidth*1000,'new_width_mm':float(np.ptp(nr[:,0])*1000),'source_profile_width_mm':(zhi-zlo)*1000,'old_profile_width_mm':float(np.ptp(ring[:,2])*1000),'new_profile_width_mm':float(np.ptp(nr[:,2])*1000),'target_profile_z_mm':[zlo*1000,zhi*1000],'old_z_mm':(np.array([ring[:,2].min(),ring[:,2].max()])*1000).tolist(),'new_z_mm':(np.array([nr[:,2].min(),nr[:,2].max()])*1000).tolist(),'max_row_move_mm':float(np.linalg.norm(move,axis=1).max()*1000)})
 edits.append(edit(n,Q,fixed));rows+=stats;trace[n]=stats
 # Exact attachment stations remain to our named sleeve/collar and cuff natural owner.
 n2=f'turned sleeve cuff {side}/0';_,_,p2=parts[n2];C=m.array(p2['attributes']['POSITION']);assert C.shape==(256,3)and np.array_equal(C[:16],seam)and np.array_equal(C[128:144],seam_i)
 co=C[:128].reshape(8,16,3);ci=C[128:].reshape(8,16,3);CC=C.copy();fixed=np.ones(len(C),bool)
 for i,ring in enumerate(co):
  v=i/7.;c=ring.mean(0);wr=ring-c
  if i in (0,7):continue
  # Rolled lip + inner cinch, closed interior longitudinal profile, independent fold sectors.
  local=(.006*np.exp(-((v-.23)/.18)**2)+.005*np.exp(-((v-.77)/.15)**2)-.002*np.exp(-((v-.52)/.18)**2))*smooth(v/.20)*smooth((1-v)/.20)
  theta=np.arctan2(wr[:,2],sgn*wr[:,0])
  if guard and guard.get('cuff_profile'):
   local=(.0045*np.sin(np.pi*v)**1.25+.0018*np.exp(-((v-.73)/.20)**2))*smooth(v/.20)*smooth((1-v)/.20)
  d=local*(1+.25*np.cos(theta-np.deg2rad(65)))
  move=unit(wr)*d[:,None]
  if guard and guard.get('cuff_scale') is not None:move*=float(guard['cuff_scale'])
  first=i*16;CC[first:first+16]=ring+move;CC[128+first:128+first+16]=ci[i]+move;fixed[first:first+16]=False;fixed[128+first:128+first+16]=False
 edits.append(edit(n2,CC,fixed))
doc['buffers'][0]['byteLength']=len(blob)
raw=json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode();raw+=b' '*(-len(raw)%4)
rawb=bytes(blob);assert len(rawb)%4==0
Path(arg.output).write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(raw)+8+len(rawb))+struct.pack('<I4s',len(raw),b'JSON')+raw+struct.pack('<I4s',len(rawb),b'BIN\0')+rawb)
r={'original':sha(src),'candidate':sha(arg.output),'guard':None if not guard else sha(arg.guard),'editedParts':edits,'sleeveSourceRows':trace,'seconds':time.monotonic()-t0}
Path(arg.receipt).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items()if k!='sleeveSourceRows'},indent=2))
