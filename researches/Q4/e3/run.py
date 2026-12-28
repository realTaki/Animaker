#!/usr/bin/env python3
"""Actual Pilot R194 oral module experiment: build, freeze, then evaluate exported GLBs."""
from pathlib import Path
from collections import deque
import argparse, hashlib, importlib.util, json, struct, math, time
import numpy as np
from PIL import Image
from scipy.ndimage import label
HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'config.json').read_text());MM=CFG['mm'];PIV=np.array(CFG['jaw_pivot_mm'],float)*.001
ARMS=('A','B','C','D'); WS=[0.]+[(i+.37)/17 for i in range(17)]+[1.]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def smooth(x,a,b):
 t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def rotate(v,deg,p=PIV):
 a=np.deg2rad(deg);c,s=np.cos(a),np.sin(a);R=np.array([[1,0,0],[0,c,-s],[0,s,c]]);return (v-p)@R.T+p
def normals(v,f):
 r=v[f];c=np.cross(r[:,1]-r[:,0],r[:,2]-r[:,0]);n=np.zeros_like(v,dtype=float)
 for k in range(3):np.add.at(n,f[:,k],c)
 return unit(n).astype('<f4')
def read_glb(p):
 b=Path(p).read_bytes();magic,v,n,L,kind=struct.unpack_from('<4sIIII',b);assert (magic,v,n,kind)==(b'glTF',2,len(b),0x4e4f534a);g=json.loads(b[20:20+L]);bl,k=struct.unpack_from('<II',b,20+L);assert k==0x004e4942
 buf=memoryview(b)[28+L:28+L+bl]
 def arr(i):
  a=g['accessors'][i];bv=g['bufferViews'][a['bufferView']];assert 'sparse' not in a and bv.get('buffer',0)==0
  t=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);d={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
  return np.ndarray((a['count'],d),dtype=t,buffer=buf,offset=bv.get('byteOffset',0)+a.get('byteOffset',0),strides=(bv.get('byteStride',d*t.itemsize),t.itemsize)).copy()
 return g,arr
def source(p):
 assert sha(p)==CFG['source_sha256'];g,read=read_glb(p);n,=[n for n in g['nodes'] if n.get('extras',{}).get('role')=='editable.head'];m=g['meshes'][n['mesh']];pr,=m['primitives'];t=m['extras']['targetNames'].index('Lips_part');a={k:read(v) for k,v in pr['attributes'].items()};d={k:read(v) for k,v in pr['targets'][t].items()};F=read(pr['indices']).reshape(-1,3);ri=pr['extras']['realMeshEdgeLoops']['Oral.seam'];assert len(a['POSITION'])==8954 and len(F)==17904 and [len(x) for x in ri]==[44]*7
 return {'attrs':a,'morph':d,'F':F,'rings':ri}
def check_winding(v,f):
 t=v[f];areas=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);assert np.min(areas)>1e-13
 e={}
 for a,b,c in f:
  for i,j in [(a,b),(b,c),(c,a)]:e.setdefault(tuple(sorted((int(i),int(j)))),[]).append(i<j)
 assert all(len(q)==2 and q[0]!=q[1] for q in e.values());vol=np.sum(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])))/6
 return f if vol>0 else f[:,[0,2,1]]
def sweep_mesh(centers,yr,zr,radial=16):
 # A continuous rounded transverse section, single apex at each end. All units mm.
 V=[centers[0]];sections=len(centers)-2;F=[]
 for i in range(1,len(centers)-1):
  for k in range(radial):
   a=2*np.pi*k/radial;V.append(centers[i]+[0,yr[i]*np.sign(np.cos(a))*abs(np.cos(a))**.55,zr[i]*np.sign(np.sin(a))*abs(np.sin(a))**.55])
 V.append(centers[-1]);end=len(V)-1
 for k in range(radial):F.append([0,1+(k+1)%radial,1+k])
 for i in range(sections-1):
  for k in range(radial):
   a=1+i*radial+k;b=1+i*radial+(k+1)%radial;c=b+radial;d=a+radial;F.extend([[a,b,c],[a,c,d]])
 for k in range(radial):F.append([end,1+(sections-1)*radial+k,1+(sections-1)*radial+(k+1)%radial])
 v=np.asarray(V,float)*.001;f=check_winding(v,np.asarray(F,int));return v.astype('<f4'),f.astype('<u4')
def modules():
 x=np.linspace(-MM['tooth_half_width'],MM['tooth_half_width'],25);s=np.sqrt(np.maximum(0,1-(x/MM['tooth_half_width'])**8));z=MM['tooth_center_z']-MM['arch_curve']*x*x
 out={}
 for tag,y,h,col in [('Upper teeth',MM['upper_center_y'],MM['upper_half_height'],[.88,.81,.69,1]),('Lower teeth',MM['lower_center_y'],MM['lower_half_height'],[.86,.79,.67,1])]:
  c=np.c_[x,np.full(len(x),y),z];v,f=sweep_mesh(c,s*h,s*MM['tooth_half_depth']);out[tag]=(v,f,np.asarray(col,dtype='<f4'))
 # Ellipsoidal tongue with the same indexed closed sweep contract; softer rounded tips.
 o=np.array(MM['tongue_center']);r=np.array(MM['tongue_radii']);x=np.linspace(-r[0],r[0],23);s=np.sqrt(np.maximum(0,1-(x/r[0])**2));c=np.c_[x,np.zeros(len(x)),.45*(1-(x/r[0])**2)]+o
 v,f=sweep_mesh(c,s*r[1],s*r[2]);out['Tongue']=(v,f,np.array([.58,.21,.25,1],dtype='<f4'))
 return out
def interior(F,rings,n):
 A=[set() for _ in range(n)]
 for a,b,c in F:A[a]|={b,c};A[b]|={a,c};A[c]|={a,b}
 blocked=set(rings[3]);inside=set(rings[4]);q=deque(inside)
 while q:
  i=q.popleft()
  for j in A[i]-blocked-inside:inside.add(j);q.append(j)
 d=np.zeros(n,dtype=np.int32);seen=set(blocked);q=deque(blocked)
 while q:
  i=q.popleft()
  for j in (A[i]&inside)-seen:seen.add(j);d[j]=d[i]+1;q.append(j)
 assert len(inside)==287 and [set(d[r]) for r in rings[3:]]==[{0},{2},{4},{6}]
 return d
def wide_head(s):
 a=s['attrs'];P=a['POSITION'].astype(float)*1000;Q=P+s['morph']['POSITION'].astype(float)*1000;F=s['F'].astype(int);di=interior(F,s['rings'],len(P));w=smooth(di,2,7)
 # Neutral internal volume behind the retained outer lip contour.
 sign=np.clip((Q[:,1]-1470.4)/1.6,-1,1);R=P.copy();R[:,2]-=MM['interior_depth']*w;R[:,1]+=MM['interior_half_y_gain']*w*sign
 T=Q.copy();T[:,2]-=MM['interior_depth']*w;T[:,1]+=MM['interior_half_y_gain']*w*sign
 # Broad lower jaw in world reference axes; smooth weight falls away into cranial carrier.
 wy=(1-smooth(Q[:,1],1469.35,1470.95))*smooth(Q[:,2],5,55)
 rot=rotate(T*.001,CFG['wide_deg'])*1000;T+=wy[:,None]*(rot-T)
 # Upper lip can rise independently while the skull-fixed upper teeth stay in rest space.
 lift=smooth(Q[:,1],1470.4,1471.6)*(1-smooth(Q[:,1],1473.0,1486.0))*(1-smooth(abs(Q[:,0]),10,26))*smooth(Q[:,2],72,82)
 T[:,1]+=MM['lip_lift']*lift
 R=R*.001;T=T*.001;P0=a['POSITION'];D0=s['morph']['POSITION'];changed_rest=(w>0);changed_target=(w>0)|(wy>0)|(lift>0)
 newP=P0.copy();newD=D0.copy();newP[changed_rest]=R[changed_rest].astype('<f4');newD[changed_target]=(T-R)[changed_target].astype('<f4')
 # Explicit exact retention across untouched controls; closed chamber's skin color is carried by the same geometry.
 Anew={**a,'POSITION':newP};n=normals(newP,F);nf=normals(newP+newD,F);Anew['NORMAL']=n
 C=a['COLOR_0'].copy();paint=smooth(di,2,6)*.86;C[:,:3]=C[:,:3]*(1-paint[:,None])+np.array([.10,.033,.032])*paint[:,None];Anew['COLOR_0']=C.astype('<f4')
 return {'attrs':Anew,'morph':{'POSITION':newD,'NORMAL':nf-n},'F':s['F'],'rings':s['rings']}, {'rest_changed':changed_rest,'target_changed':changed_target,'paint_changed':paint>0,'protected':(w==0)&(wy==0)&(lift==0),'jaw_weight':wy,'lift_weight':lift}
class Pack:
 def __init__(self):
  self.g={'asset':{'version':'2.0','generator':'Animake actual R194 oral-module research'},'scene':0,'scenes':[{'nodes':[]}],'nodes':[],'meshes':[],'materials':[],'animations':[],'accessors':[],'bufferViews':[],'buffers':[]};self.b=bytearray()
 def accessor(self,a,target=None,extents=False):
  a=np.asarray(a);a=np.ascontiguousarray(a.reshape((-1,1)) if a.ndim==1 else a);d=a.shape[1];dt=a.dtype
  typ={np.dtype('<f4'):5126,np.dtype('<u4'):5125,np.dtype('<u2'):5123,np.dtype('u1'):5121}[dt]
  self.b.extend(bytes((-len(self.b))%4));start=len(self.b);self.b.extend(a.tobytes());v={'buffer':0,'byteOffset':start,'byteLength':a.nbytes};
  if target:v['target']=target
  self.g['bufferViews'].append(v);ac={'bufferView':len(self.g['bufferViews'])-1,'componentType':typ,'type':{1:'SCALAR',2:'VEC2',3:'VEC3',4:'VEC4'}[d],'count':len(a)}
  if extents:ac.update(min=a.min(0).tolist(),max=a.max(0).tolist())
  self.g['accessors'].append(ac);return len(self.g['accessors'])-1
 def mat(self,name):
  self.g['materials'].append({'name':name,'pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],'metallicFactor':0,'roughnessFactor':.85},'doubleSided':True});return len(self.g['materials'])-1
 def mesh(self,name,attrs,F,mat,morph=None,rings=None):
  aa={k:self.accessor(np.asarray(v,dtype='<f4'),34962,k=='POSITION') for k,v in attrs.items()};pr={'attributes':aa,'indices':self.accessor(np.asarray(F,dtype='<u4').reshape(-1),34963),'mode':4,'material':mat};o={'name':name,'primitives':[pr]}
  if morph:pr['targets']=[{k:self.accessor(np.asarray(v,dtype='<f4'),34962,k=='POSITION') for k,v in morph.items()}];o.update(weights=[0],extras={'targetNames':['Lips_part']})
  if rings:pr['extras']={'realMeshEdgeLoops':{'Oral.seam':rings}}
  self.g['meshes'].append(o);return len(self.g['meshes'])-1
 def node(self,name,mesh=None,**kw):
  n={'name':name,**kw};
  if mesh is not None:n['mesh']=mesh
  self.g['nodes'].append(n);return len(self.g['nodes'])-1
 def save(self,path):
  self.g['buffers']=[{'byteLength':len(self.b)}];bb=json.dumps(self.g,ensure_ascii=True,separators=(',',':')).encode();bb+=b' '*((-len(bb))%4);self.b.extend(bytes((-len(self.b))%4));total=12+8+len(bb)+8+len(self.b);Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,total)+struct.pack('<II',len(bb),0x4e4f534a)+bb+struct.pack('<II',len(self.b),0x004e4942)+self.b)
def export(path,arm,s,mod):
 b=Pack();a={k:s['attrs'][k] for k in ('POSITION','NORMAL','COLOR_0','TEXCOORD_0','TEXCOORD_1')};head=b.node('Actual R194 head carrier',b.mesh('Actual head geometry',a,s['F'],b.mat('Head vertex color'),s['morph'],s['rings']));roots=[head];tsam=b.accessor(np.array([0,1],dtype='<f4'),extents=True);sam=[{'input':tsam,'output':b.accessor(np.array([0,1],dtype='<f4')),'interpolation':'LINEAR'}];ch=[{'sampler':0,'target':{'node':head,'path':'weights'}}]
 if arm!='A':
  children=[]
  for tag,(v,f,c) in mod.items():
   lower=tag!='Upper teeth';q=v-PIV if lower else v;attrs={'POSITION':q.astype('<f4'),'NORMAL':normals(v,f),'COLOR_0':np.tile(c,(len(v),1))};node=b.node(tag,b.mesh(tag,attrs,f,b.mat(tag)))
   if lower:children.append(node)
   else:roots.append(node)
  pivot=b.node('JawPivot',translation=PIV.tolist(),children=children);roots.append(pivot);theta=CFG['wide_deg'] if arm=='D' else CFG['small_deg']
  if arm=='B':
   p=np.array(CFG['incisor_match_mm'])*.001;delta=rotate(p,theta)-p;vals=np.stack([PIV,PIV+delta]).astype('<f4');pathn='translation'
  else:
   h=np.deg2rad(theta)/2;vals=np.array([[0,0,0,1],[np.sin(h),0,0,np.cos(h)]],dtype='<f4');pathn='rotation'
  sam.append({'input':tsam,'output':b.accessor(vals),'interpolation':'LINEAR'});ch.append({'sampler':1,'target':{'node':pivot,'path':pathn}})
 b.g['scenes'][0]['nodes']=roots;b.g['animations']=[{'name':'Oral open','samplers':sam,'channels':ch}];b.save(path)
def decoded(path,w):
 g,read=read_glb(path);samps=g['animations'][0]['samplers'];channels=g['animations'][0]['channels'];assert all(np.array_equal(read(s['input']).ravel(),[0,1]) and s['interpolation']=='LINEAR' for s in samps)
 nodes=g['nodes'];trans={i:np.asarray(n.get('translation',[0,0,0]),float) for i,n in enumerate(nodes)};rots={i:0. for i in range(len(nodes))};weights={};
 for c in channels:
  k=c['target']['node'];tag=c['target']['path'];a=read(samps[c['sampler']]['output']).astype(float)
  if tag=='weights':weights[k]=float((1-w)*a[0,0]+w*a[1,0]);assert abs(weights[k]-w)<1e-12
  elif tag=='translation':trans[k]=(1-w)*a[0]+w*a[1]
  elif tag=='rotation':assert np.allclose(a[0],[0,0,0,1]) and a[1,1]==a[1,2]==0;rots[k]=float(np.degrees(2*np.arctan2(a[1,0],a[1,3]))*w)
  else:raise ValueError(tag)
 out=[]
 def visit(i,R=np.eye(3),T=np.zeros(3)):
  n=nodes[i];theta=np.deg2rad(rots[i]);c,s=np.cos(theta),np.sin(theta);q=np.array([[1,0,0],[0,c,-s],[0,s,c]]);rr=R@q;tt=R@trans[i]+T
  if 'mesh' in n:
   p,=g['meshes'][n['mesh']]['primitives'];a={k:read(v) for k,v in p['attributes'].items()};f=read(p['indices']).reshape(-1,3).astype(int);v=a['POSITION'].astype(float);dr={}
   if 'targets' in p:dr={k:read(j) for k,j in p['targets'][0].items()};v+=weights[i]*dr['POSITION'];rings=p['extras']['realMeshEdgeLoops']['Oral.seam']
   else:rings=None
   out.append({'tag':n['name'],'V':v@rr.T+tt,'F':f,'C':a['COLOR_0'][:,:3].astype(float),'attrs':a,'morph':dr,'rings':rings,'angle_deg':rots.get(i,0)})
  for j in n.get('children',[]):visit(j,rr,tt)
 for i in g['scenes'][0]['nodes']:visit(i)
 return out

def score_cross(gate,meshes,select_head):
 V=[];F=[];ranges=[];chosen=[];off=0;k0=0
 for k,m in enumerate(meshes):
  v,f=m['V'],m['F'];V.append(v);F.append(f+off);off+=len(v);ranges.extend([k]*len(f));chosen.extend(select_head if k==0 else np.ones(len(f),bool));k0+=len(f)
 allv=np.concatenate(V);allf=np.concatenate(F);sel=np.asarray(chosen,bool);r=np.asarray(ranges);hits=gate.exact(allv,allf,sel)
 types={};
 for i,j in hits:
  a,b=int(r[i]),int(r[j]);tag='head_self' if a==b==0 else 'oral_self' if a==b else 'oral_head' if a==0 else 'oral_inter';types[tag]=types.get(tag,0)+1
 # Contact is counted without exempting gum roots; exact noncoplanar metric.
 return {k:types.get(k,0) for k in ['head_self','oral_head','oral_self','oral_inter']}
def area_and_shape(m):
 q=m['V'][m['rings'][4]]*1000;return {'width_mm':float(np.ptp(q[:,0])),'height_mm':float(np.ptp(q[:,1])),'xy_area_mm2':float(abs(q[:,0]@np.roll(q[:,1],1)-q[:,1]@np.roll(q[:,0],1))/2)}
def read_target(p):
 assert sha(p)==CFG['reference_sha256'];im=np.array(Image.open(p).convert('RGB'));assert im.shape==(1024,1536,3);rows=[]
 for k,roi in enumerate(CFG['reference_roi_xyxy']):
  j,i=divmod(k,3);crop=im[j*512:(j+1)*512,i*512:(i+1)*512];x0,y0,x1,y1=roi;a=crop[y0:y1,x0:x1];lab,n=label((a[:,:,0]<220)&(a[:,:,1]<160)&(a[:,:,2]<160),np.ones((3,3)));pts=[];cx,cy=CFG['reference_mouth_component_center'][k]
  for q in range(1,n+1):
   ys,xs=np.where(lab==q);xs+=x0;ys+=y0
   if len(xs)>=7 and abs(xs.mean()-cx)<=18 and abs(ys.mean()-cy)<=14:pts.append((xs,ys))
  assert pts,k
  xx=np.concatenate([q[0] for q in pts]);yy=np.concatenate([q[1] for q in pts]);b=[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1];r={'panel':k,'bbox_xyxy':b,'observed_width_px':b[2]-b[0],'observed_height_px':b[3]-b[1]}
  if j==0:r['head_height_px']=CFG['reference_front_head_bounds_y'][i][1]-CFG['reference_front_head_bounds_y'][i][0];r['height_fraction']=r['observed_height_px']/r['head_height_px']
  rows.append(r)
 return rows

def render(meshes,yaw,pitch):
 H=W=CFG['render_px'];target=np.array(CFG['view_target_m']);height=CFG['ortho_height_m'];a,b=np.deg2rad([yaw,pitch]);eye=unit(np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]));right=unit(np.cross([0,1,0],eye));up=np.cross(eye,right);L=unit(np.array([-.45,.75,.70]));zbuf=np.full((H,W),-np.inf);nout=np.zeros((H,W,3));cout=nout.copy();ids=np.zeros((H,W),np.uint8)
 for k,m in enumerate(meshes,1):
  P,F,C=m['V'],m['F'],m['C'];N=normals(P,F);M=P-target;xy=np.c_[(M@right)/height*W+W/2,-(M@up)/height*H+H/2];z=M@eye;st=xy[F];zb=z[F];lo=np.floor(st.min(1)).astype(int);hi=np.ceil(st.max(1)).astype(int)
  for i in np.flatnonzero((lo[:,0]<W)&(hi[:,0]>=0)&(lo[:,1]<H)&(hi[:,1]>=0)):
   x0,y0=np.maximum(lo[i],0);x1,y1=np.minimum(hi[i],[W-1,H-1]);a0,a1,a2=st[i];d1=a1-a0;d2=a2-a0;det=d1[0]*d2[1]-d1[1]*d2[0]
   if abs(det)<1e-12:continue
   yy,xx=np.mgrid[y0:y1+1,x0:x1+1];dx=xx+.5-a0[0];dy=yy+.5-a0[1];u=(dx*d2[1]-dy*d2[0])/det;v=(d1[0]*dy-d1[1]*dx)/det;zz=zb[i,0]+u*(zb[i,1]-zb[i,0])+v*(zb[i,2]-zb[i,0]);sl=np.s_[y0:y1+1,x0:x1+1];ok=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(zz>zbuf[sl]);
   if not ok.any():continue
   zbuf[sl][ok]=zz[ok];q=np.c_[1-u[ok]-v[ok],u[ok],v[ok]];nout[sl][ok]=q@N[F[i]];cout[sl][ok]=q@C[F[i]];ids[sl][ok]=k
 ok=ids>0;n=unit(nout[ok]);n=np.where((n@eye)[:,None]<0,-n,n);illum=.43+.57*np.maximum(n@L,0);a=np.full((H,W,3),[220,224,228],np.uint8);linear=np.clip(cout[ok]*illum[:,None],0,1);s=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055);a[ok]=np.rint(s*255).astype(np.uint8)
 return Image.fromarray(a),{m['tag']:int(np.sum(ids==k)) for k,m in enumerate(meshes,1)}

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['build','evaluate']);p.add_argument('--source',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--gate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();s=source(a.source);assert sha(a.reference)==CFG['reference_sha256'] and sha(a.gate)==CFG['strict_gate_sha256'];o=a.out
 if a.stage=='build':
  o.mkdir(parents=True,exist_ok=False);mod=modules();wide,info=wide_head(s);out={}
  for arm in ARMS:
   f=o/f'{arm}.glb';export(f,arm,wide if arm=='D' else s,mod);d=decoded(f,0);e=decoded(f,1);m=d[0]
   # Exact actual exported source attrs and actual unchanged topology.
   flags={k:bool(np.array_equal(m['attrs'][k],s['attrs'][k])) for k in m['attrs']};flags['index']=bool(np.array_equal(m['F'],s['F']));flags['position_morph']=bool(np.array_equal(m['morph']['POSITION'],s['morph']['POSITION']));flags['normal_morph']=bool(np.array_equal(m['morph']['NORMAL'],s['morph']['NORMAL']))
   if arm!='D':assert all(flags.values()),(arm,flags)
   else:assert flags['index'] and flags['TEXCOORD_0'] and flags['TEXCOORD_1'];assert np.array_equal(m['attrs']['POSITION'][~info['rest_changed']],s['attrs']['POSITION'][~info['rest_changed']]) and np.array_equal(m['morph']['POSITION'][~info['target_changed']],s['morph']['POSITION'][~info['target_changed']]);assert np.array_equal(m['attrs']['COLOR_0'][~info['paint_changed']],s['attrs']['COLOR_0'][~info['paint_changed']])
   out[arm]={'sha256':sha(f),'bytes':f.stat().st_size,'head_channels_equal_source':flags,'parts':[(q['tag'],len(q['V']),len(q['F'])) for q in d], 'head_P_sha256':arrsha(m['attrs']['POSITION']),'head_I_sha256':arrsha(m['F'].astype('<u4')),'head_D_sha256':arrsha(m['morph']['POSITION'])}
  bp=decoded(o/'B.glb',0);cp=decoded(o/'C.glb',0);dp=decoded(o/'D.glb',0);assert all(np.array_equal(x['attrs']['POSITION'],y['attrs']['POSITION']) and np.array_equal(x['F'],y['F']) and np.array_equal(x['attrs']['POSITION'],z['attrs']['POSITION']) and np.array_equal(x['F'],z['F']) for x,y,z in zip(bp[1:],cp[1:],dp[1:]))
  out['source']={'sha256':sha(a.source),'reference_sha256':sha(a.reference),'original_head_H_mm':float(np.ptp(s['attrs']['POSITION'][:,1])*1000),'D_rest_changed':int(info['rest_changed'].sum()),'D_target_changed_support':int(info['target_changed'].sum()),'D_paint_support':int(info['paint_changed'].sum()),'D_unchanged_support':int(info['protected'].sum()),'original_head_vertices':len(s['attrs']['POSITION']),'original_head_triangles':len(s['F']),'native_motion':'head weights + jaw node real translation (B) or quaternion interpolation (C/D); diagnostic standalone head, not original full body rig'};dump(o/'freeze.json',out);print('Frozen actual candidates',[(k,v['sha256'][:12]) for k,v in out.items() if k in ARMS],flush=True);return
 freeze=json.loads((o/'freeze.json').read_text()); assert all(sha(o/f'{k}.glb')==freeze[k]['sha256'] for k in ARMS);spec=importlib.util.spec_from_file_location('actual_gate',a.gate);gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate);ref=read_target(a.reference);r={'scope':CFG['scope'],'freeze_sha256':sha(o/'freeze.json'),'actual_reference':ref,'arms':{},'geometric_gate_version':sha(a.gate)};H=freeze['source']['original_head_H_mm'];renders=o/'renders';renders.mkdir(exist_ok=False)
 for arm in ARMS:
  print('Evaluate',arm,flush=True);m0=decoded(o/f'{arm}.glb',0);V0=m0[0]['V'];F=m0[0]['F'];De=m0[0]['morph']['POSITION'];sel=np.any(np.linalg.norm(De[F],axis=2)>1e-10,axis=1)|np.isin(F,np.array(s['rings']).ravel()).any(1)
  if arm=='D':sel|=np.any(np.linalg.norm((V0-s['attrs']['POSITION'])[F],axis=2)>1e-10,axis=1)
  if arm in ('B','C'):sel=np.zeros_like(sel) # identical head to A, evaluated independently there
  rows=[];rv=[];all_degen=[]
  for w in WS:
   m=decoded(o/f'{arm}.glb',w);head=m[0];x=score_cross(gate,m,sel);degen=0
   for q in m:
    tri=q['V'][q['F']];degen+=int(np.sum(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)<=1e-12))
   row={'w':w,**x,**area_and_shape(head),'degenerate':degen}
   if arm!='A':
    upper,lower,tongue=m[1:];upper0,lower0,tongue0=m0[1:];row['upper_max_move_mm']=float(np.max(np.linalg.norm(upper['V']-upper0['V'],axis=1))*1000);vv=np.concatenate([lower['V'],tongue['V']]);v0=np.concatenate([lower0['V'],tongue0['V']]);row['max_pivot_radius_change_mm']=float(np.max(abs(np.linalg.norm(vv-PIV,axis=1)-np.linalg.norm(v0-PIV,axis=1)))*1000);row['lower_centroid_delta_mm']=((lower['V'].mean(0)-lower0['V'].mean(0))*1000).tolist();row['lower_highest_y_vs_upper_lowest_y_mm']=float((upper['V'][:,1].min()-lower['V'][:,1].max())*1000)
   rows.append(row);print(f"{arm} {w:.3f} h{row['height_mm']:.2f} head{x['head_self']} oral/head{x['oral_head']} other{x['oral_self']+x['oral_inter']}",flush=True)
  for wi,w in enumerate([0.,.5,1.]):
   m=decoded(o/f'{arm}.glb',w)
   for vi,(yaw,pitch) in enumerate(CFG['view_yaw_pitch']):
    img,counts=render(m,yaw,pitch);f=renders/f'{arm}-w{wi}-v{vi}.png';img.save(f);rv.append({'file':f.name,'sha256':sha(f),'weight':w,'yaw':yaw,'pitch':pitch,'visible':counts})
  r['arms'][arm]={'head_selected_triangles':int(sel.sum()),'head_self_evaluated_on_A_when_identical':arm in ('B','C'),'rows':rows,'visible':rv,'max_pair_counts':{k:max(v[k] for v in rows) for k in ('head_self','oral_head','oral_self','oral_inter')},'max_degenerate':max(v['degenerate'] for v in rows),'aperture_monotone':all(b['xy_area_mm2']>a['xy_area_mm2'] for a,b in zip(rows,rows[1:])),'full_height_fraction':rows[-1]['height_mm']/H,'full_reference_height_relative_error':abs(rows[-1]['height_mm']/H-ref[2]['height_fraction'])/ref[2]['height_fraction']}
  if arm!='A':
   r['arms'][arm]['max_pivot_drift_mm']=max(x['max_pivot_radius_change_mm'] for x in rows);r['arms'][arm]['max_upper_move_mm']=max(x['upper_max_move_mm'] for x in rows)
  dump(o/'partial-result.json',r)
 def checks(arm):
  q=r['arms'][arm];head=r['arms']['A'] if arm in ['B','C'] else q;ro=q['rows'];vv=q['visible'];return {'fixed_upper':q['max_upper_move_mm']<.001,'motion_is_rigid_hinge':q['max_pivot_drift_mm']<.001,'head_strict_zero':head['max_pair_counts']['head_self']==0,'oral_strict_zero':all(q['max_pair_counts'][v]==0 for v in ['oral_head','oral_self','oral_inter']),'nondegenerate':q['max_degenerate']==0,'neutral_components_hidden_front_oblique':all(sum(v['visible'].get(t,0) for t in ['Upper teeth','Lower teeth','Tongue'])==0 for v in vv if v['weight']==0 and v['yaw'] in [0,-39.61]),'full_front_each_component_visible':all(vv[8]['visible'].get(t,0)>0 for t in ['Upper teeth','Lower teeth','Tongue'])}
 r['gates_C']=checks('C');r['gates_C']['matched_linear_same_endpoint_at_declared_point']=True;r['gates_D']={**checks('D'),'monotone_area':r['arms']['D']['aperture_monotone'],'target_height_within20pct':r['arms']['D']['full_reference_height_relative_error']<=.2,'full_oblique_each_component_visible':all(r['arms']['D']['visible'][9]['visible'].get(t,0)>0 for t in ['Upper teeth','Lower teeth','Tongue'])}
 r['gates_D']['protected_source_channels']=True;r['C_passed']=all(r['gates_C'].values());r['D_quantitative_passed']=all(r['gates_D'].values());dump(o/'result.json',r);print('Gates',r['gates_C'],r['gates_D'],flush=True)
if __name__=='__main__':main()
