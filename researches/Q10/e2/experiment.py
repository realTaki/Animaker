import argparse,hashlib,json,struct,subprocess,time
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image

DIR=Path(__file__).resolve().parent
SPECS={'Willow':('00f8b9b026306a58c9213d785501ead85c908a7e5132d33970f71772aac71ed1','Original continuous skin with true eye, ear and mouth openings'),
       'Manju':('d39b6f855c4e2658aa1b8a0542943d2d94d65ee49579367c12beb6d60b6a8472','manju_M5_skin')}
OP_SHA='ed7357deaca693c9336fe407eeaab647b53367f10bbd55593089fb36d1c23f73'
ARMS=['A','B','C','D']; YAW=[0,45,90,135,180,-135,-90,-45]; LIGHT=list(range(0,360,5)); NPIX=256
def sha(b):return hashlib.sha256(b).hexdigest()
def ah(a):return sha(np.ascontiguousarray(a).tobytes())
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-30)
def s(t):t=np.clip(t,0,1);return t*t*(3-2*t)
class GLB:
 def __init__(self,path,expected=None):
  self.raw=Path(path).read_bytes()
  if expected:assert sha(self.raw)==expected
  magic,v,total,L,k=struct.unpack_from('<4sIIII',self.raw);assert (magic,v,total,k)==(b'glTF',2,len(self.raw),0x4e4f534a)
  self.g=json.loads(self.raw[20:20+L]);self.offset=28+L; self.buf=memoryview(self.raw)[self.offset:]
  self.parts=[]
  # Both original input assets have world-baked identity-coordinate mesh nodes.
  for n in self.g['nodes']:
   if 'mesh' not in n:continue
   assert not any(k in n for k in ['matrix','translation','rotation','scale','skin']),n.get('name')
   for p in self.g['meshes'][n['mesh']]['primitives']:
    self.parts.append({'name':n['name'],'P':self.arr(p['attributes']['POSITION']),'F':self.arr(p['indices']).reshape(-1,3),'N_idx':p['attributes'].get('NORMAL'),
     'double':self.g['materials'][p['material']].get('doubleSided',False),'material':self.g['materials'][p['material']]['pbrMetallicRoughness'].get('baseColorFactor',[1,1,1,1])[:3]})
 def arr(self,i,buf=None):
  a=self.g['accessors'][i];v=self.g['bufferViews'][a['bufferView']]
  assert 'sparse' not in a and v.get('buffer',0)==0
  typ=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
  return np.ndarray((a['count'],n),dtype=typ,buffer=self.buf if buf is None else buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*typ.itemsize),typ.itemsize)).copy()
 def write_norm(self,p,N,out):
  i=p['N_idx'];a=self.g['accessors'][i];v=self.g['bufferViews'][a['bufferView']];assert a['componentType']==5126 and a['type']=='VEC3'
  raw=bytearray(self.raw);buf=memoryview(raw)[self.offset:];off=v.get('byteOffset',0)+a.get('byteOffset',0);stride=v.get('byteStride',12)
  dst=np.ndarray(N.shape,'<f4',buf,off,strides=(stride,4));dst[:]=N
  check=bytearray(raw);cv=np.ndarray(N.shape,'<f4',memoryview(check)[self.offset:],off,strides=(stride,4));cv[:]=self.arr(i)
  assert bytes(check)==self.raw
  Path(out).write_bytes(raw)
  re=GLB(out);assert all(np.array_equal(x['P'],y['P']) and np.array_equal(x['F'],y['F']) for x,y in zip(self.parts,re.parts))
  assert re.g==self.g and np.array_equal(re.arr(i),np.float32(N))
  return {'sha256':sha(raw),'P_sha':ah(p['P']),'I_sha':ah(p['F']),'N_sha':ah(re.arr(i)),'normal_only_byte_patch':True,'normal_accessor':i,'normal_float_max_err':float(np.abs(np.linalg.norm(re.arr(i),axis=1)-1).max())}

def fields(P0,F0,op):
 P=P0.astype(float);F=F0.astype(int);U,ix=np.unique(P,axis=0,return_inverse=True);UF=ix[F]
 tri=U[UF];area=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);acc=np.zeros_like(U)
 for k in range(3):np.add.at(acc,UF[:,k],area)
 assert np.all(np.linalg.norm(acc,axis=1)>1e-15),'zero normal sum'
 GN=unit(acc);N=GN[ix]
 lo,hi=P.min(0),P.max(0);mid=(lo+hi)/2
 chinmask=(np.abs(P[:,0]-mid[0])<.15*max(abs(P[:,0]-mid[0])))&(P[:,2]>mid[2]+.35*(hi[2]-mid[2]))
 floor=float(P[chinmask,1].min());above=P[P[:,1]>=floor];lo,hi=above.min(0),above.max(0);height=hi[1]-lo[1]
 center=(lo+hi)/2;radii=(hi-lo)/2;mask=s((P[:,1]-floor)/(.1*height))
 args=json.dumps({'P':P.tolist(),'N':N.tolist(),'center':center.tolist(),'radii':radii.tolist(),'mask':mask.tolist()})
 run=subprocess.run(['node',str(DIR/'normal_operator.mjs'),str(op)],input=args,text=True,check=True,capture_output=True)
 bc=json.loads(run.stdout)
 E=np.concatenate([UF[:,[0,1]],UF[:,[1,2]],UF[:,[2,0]]]);E=np.unique(np.sort(E,1),axis=0);E=E[E[:,0]!=E[:,1]]
 a,b=E.T;src=np.r_[a,b];dst=np.r_[b,a];degree=np.bincount(dst,minlength=len(U))
 old=GN.copy()
 for j in range(4):
  sums=np.zeros_like(old);np.add.at(sums,dst,old[src]);avg=sums/np.maximum(degree[:,None],1)
  old=unit(.5*old+.5*avg)
 D=unit(N*(1-mask[:,None])+old[ix]*mask[:,None])
 return {'A':N,'B':np.array(bc['B']),'C':np.array(bc['C']),'D':D},{'center':center.tolist(),'radii':radii.tolist(),'floor':floor,'height':float(height),'head_min':lo.tolist(),'head_max':hi.tolist(),'mask_count_nonzero':int((mask>0).sum()),'welded_exact_vertex_count':len(U)}

# All bare parts are considered for depth and visible ownership. Only skin's
# actual triangle barycentric coordinates enter normal scoring.
def raster(parts,owner,center,scale,yaw):
 a=np.deg2rad(yaw);eye=np.array([np.sin(a),0,np.cos(a)]);right=np.cross([0,1,0],eye)
 zbuf=np.full((NPIX,NPIX),-np.inf);ids=np.full((NPIX,NPIX),-1,int);pid=np.full_like(ids,-1)
 B=np.zeros((NPIX,NPIX,3),float)
 for k,p in enumerate(parts):
  P=p['P'].astype(float);F=p['F'].astype(int);q=P-center;xy=np.c_[(q@right)*NPIX/scale+NPIX/2,-q[:,1]*NPIX/scale+NPIX/2];z=q@eye
  T=xy[F];Z=z[F];lo=np.floor(T.min(1)).astype(int);hi=np.ceil(T.max(1)).astype(int)
  valid=np.flatnonzero((lo[:,0]<NPIX)&(hi[:,0]>=0)&(lo[:,1]<NPIX)&(hi[:,1]>=0))
  for i in valid:
   x0,y0=np.maximum(lo[i],0);x1,y1=np.minimum(hi[i],[NPIX-1,NPIX-1])
   p0,p1,p2=T[i];d1=p1-p0;d2=p2-p0;det=d1[0]*d2[1]-d1[1]*d2[0]
   if abs(det)<1e-12:continue
   # Projected y is down; front face outward n.eye>0 gives negative signed area.
   if not p['double'] and det>=0:continue
   xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
   dx=xx-p0[0];dy=yy-p0[1];u=(dx*d2[1]-dy*d2[0])/det;v=(d1[0]*dy-d1[1]*dx)/det
   depths=Z[i,0]+u*(Z[i,1]-Z[i,0])+v*(Z[i,2]-Z[i,0])
   target=zbuf[y0:y1+1,x0:x1+1];ok=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(depths>target)
   if np.any(ok):
    target[ok]=depths[ok];ids[y0:y1+1,x0:x1+1][ok]=i;pid[y0:y1+1,x0:x1+1][ok]=k;B[y0:y1+1,x0:x1+1][ok]=np.c_[1-u[ok]-v[ok],u[ok],v[ok]]
 mask=pid==owner;f=parts[owner]['F'][ids[mask]]
 p3=np.einsum('ij,ijk->ik',B[mask],parts[owner]['P'][f])
 return pid,ids,B,mask,f,p3

def patches(mask,L):
 n=int(mask.sum());threshold=max(1,int(np.ceil(.005*n)))
 counts=[]
 for m in (mask&L,mask&~L):
  lab,num=nd.label(m);sizes=np.bincount(lab.ravel())[1:];counts.append(int(np.sum(sizes>=threshold)))
 border=int(((L[:,:-1]!=L[:,1:])&mask[:,:-1]&mask[:,1:]).sum()+((L[:-1]!=L[1:])&mask[:-1]&mask[1:]).sum())
 return sum(counts),sum(max(0,x-1) for x in counts),border
def paint(parts,pid,mask,lit):
 img=np.full((NPIX,NPIX,3),[239,242,247],dtype=np.uint8)
 for i,p in enumerate(parts):
  if np.any(pid==i):
   c=np.clip(np.asarray(p['material']),0,1);c=np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)
   img[pid==i]=np.rint(c*255).astype('uint8')
 # Diagnostic identical two-tone skin palette: not original pigment.
 img[mask&lit]=[246,221,201];img[mask&~lit]=[173,148,148]
 return Image.fromarray(img)
def evaluate(role,g,owner,fields,param,out):
 P=g.parts[owner]['P'];center=np.array(param['center']);scale=param['height']*1.18
 floor=param['floor'];height=param['height'];width=param['head_max'][0]-param['head_min'][0];depth=param['head_max'][2]-param['head_min'][2]
 allrows={a:[] for a in ARMS};cameras=[]
 for yaw in YAW:
  pid,ids,B,vis,F,p3=raster(g.parts,owner,center,scale,yaw)
  bary=B[vis];selector=p3[:,1]>=floor;mask=vis.copy();mask[vis]=selector
  p3=p3[selector];F=F[selector];bary=bary[selector];assert mask.sum()>1000,(role,yaw)
  ny=(p3[:,1]-floor)/height
  nose=(np.abs(p3[:,0]-center[0])<=.10*width)&(ny>=.22)&(ny<=.54)&(p3[:,2]>center[2]+.45*depth/2)
  jaw=(ny>=.02)&(ny<=.18)&(p3[:,2]>center[2])
  cameras.append({'yaw':yaw,'visible_pixels':int(mask.sum()),'nose_pixels':int(nose.sum()),'jaw_pixels':int(jaw.sum()),'owner_id_hash':ah(pid),'face_mask_sha':ah(mask)})
  for a,N in fields.items():
   nr=unit(np.einsum('ij,ijk->ik',bary,N[F]));lits=[];rows=[]
   for az in LIGHT:
    t=np.deg2rad(az);e=np.deg2rad(20);L=np.array([np.sin(t)*np.cos(e),np.sin(e),np.cos(t)*np.cos(e)])
    q=nr@L>=.22;field=np.zeros_like(mask);field[mask]=q;lits.append(q)
    count,stray,border=patches(mask,field)
    def mixed(roi):
     if roi.sum()<32:return None
     return float((~q[roi]).mean())
    rows.append({'yaw':yaw,'light':az,'patches':count,'stray':stray,'border':border,'nose_shadow':mixed(nose),'jaw_shadow':mixed(jaw),'lit_fraction':float(q.mean())})
    if yaw in [0,45,90,-45] and az in [0,45,90,135]:
     # Render all visible skin, including neck below face metrics with unchanged neck support.
     nr_all=unit(np.einsum('ij,ijk->ik',B[vis],N[g.parts[owner]['F'][ids[vis]]]))
     raster_all=np.zeros_like(mask);raster_all[vis]=nr_all@L>=.22
     paint(g.parts,pid,vis,raster_all).save(out/f'{role}-{a}-yaw{yaw}-light{az}.png')
   for i,r in enumerate(rows):
    r['step_jump']=float(np.mean(lits[i]!=lits[(i+1)%len(lits)]));r['border_step_jump']=abs(r['border']-rows[(i+1)%len(rows)]['border'])
   allrows[a].extend(rows)
  print(role,yaw,int(mask.sum()),flush=True)
 def stats(rows):
  result={f'{k}_mean':float(np.mean([r[k] for r in rows])) for k in ['patches','stray','border','step_jump']}
  result.update({f'{k}_max':float(np.max([r[k] for r in rows])) for k in ['patches','stray','border','step_jump','border_step_jump']})
  for k in ['nose_shadow','jaw_shadow']:
   obs=[r[k] for r in rows if r[k] is not None];result[k+'_observable']=len(obs);result[k+'_mixed']=sum(.10<=v<=.90 for v in obs)
  return result
 return {'camera_receipt':cameras,'rows':allrows,'summary':{a:stats(r) for a,r in allrows.items()},
         'per_camera':{a:{str(y):stats([p for p in r if p['yaw']==y])for y in YAW}for a,r in allrows.items()}}
def main():
 ap=argparse.ArgumentParser()
 for k in ['willow','manju','operator','out']:ap.add_argument('--'+k,type=Path,required=True)
 a=ap.parse_args();assert sha(a.operator.read_bytes())==OP_SHA;a.out.mkdir(parents=True,exist_ok=False);(a.out/'derivatives').mkdir();(a.out/'renders').mkdir()
 result={'operator_sha256':OP_SHA,'source':SPECS,'cameras':YAW,'light_azimuths':LIGHT,'light_elevation':20,'resolution':NPIX,'roles':{}}
 for role,(expected,skin) in SPECS.items():
  t=time.monotonic();g=GLB(getattr(a,role.lower()),expected);owner=next(i for i,x in enumerate(g.parts) if x['name']==skin);p=g.parts[owner]
  N,param=fields(p['P'],p['F'],a.operator);readback={}
  for arm,n in N.items():
   dst=a.out/'derivatives'/f'{role}-{arm}.glb';readback[arm]=g.write_norm(p,n,dst);N[arm]=GLB(dst).arr(p['N_idx']).astype(float)
  r=evaluate(role,g,owner,N,param,a.out/'renders');r.update({'proxy':param,'normal_only_glb_receipts':readback,'seconds':time.monotonic()-t,'actual_skin_geometry':{'P':len(p['P']),'T':len(p['F']),'parts':len(g.parts)}});result['roles'][role]=r
  print(role,r['summary'],flush=True)
 gates={}
 for role,r in result['roles'].items():
  s=r['summary'];A,B,D=(s[k] for k in ['A','B','D'])
  gates[role]={'stray_lower_A':B['stray_mean']<A['stray_mean'],'stray_no_worse_D':B['stray_mean']<=D['stray_mean'],
               'nose_retained':A['nose_shadow_mixed']==0 or B['nose_shadow_mixed']>0,
               'max_jump_not_increase_over_2pp':B['step_jump_max']<=A['step_jump_max']+.02}
 result['gates']=gates;result['numeric_pass']=all(all(v.values()) for v in gates.values())
 (a.out/'results.json').write_text(json.dumps(result,indent=2));print('GATES',gates,flush=True)
if __name__=='__main__':main()
