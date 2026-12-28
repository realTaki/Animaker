"""Private actual geometry diagnostic, no publisher textures/material data.
Colors are independent semantic matte indicators; original source winding and
authored corner normals only. No source export beyond private eval arrays.
"""
import os
from pathlib import Path
import numpy as np,json,hashlib,math,time
from PIL import Image,ImageDraw,ImageFont
p=Path(os.environ['ANIMAKER_FISCHL_PREPARE_DIR']).resolve();sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
repository=Path(__file__).resolve().parents[4]
if p==repository or repository in p.parents: raise ValueError('Choose an external research directory')
expected={'private-component-receipt.json':'574c481995a33c40d5a54cb3b3cc1616c1eaf03381ed4cc0876bddc931561745','private-geometry-arrays.json':'0cc731c0ebd4e849f14cef75d3d6e0d5179d46f6ea9183aaeda71dcd7c8df462'}
for name,digest in expected.items():
 if sha(p/name)!=digest: raise ValueError(f'Original prepared input differs: {name}; verify native Blender import and source before comparing')
inv=json.loads((p/'private-component-receipt.json').read_text());data={x['name']:x for x in json.loads((p/'private-geometry-arrays.json').read_text())}
B=next(o for o in inv['objects']if o['name']=='Body');hair=B['groups'][0]['components'];assert [x['T']for x in hair][15]==50 and hair[8]['T']==74 and hair[7]['T']==60
def ti(i):return np.array(hair[i]['triangle_indices'],np.int32)
class Part:
 def __init__(self,name,src,ids,color):
  d=data[src];I=np.array(d['I'],np.int32);ids=np.arange(len(I),dtype=np.int32)if ids is None else np.asarray(ids,np.int32);used=np.unique(I[ids]);self.P=np.asarray(d['P'])[used];self.I=np.searchsorted(used,I[ids]).astype(np.int32);self.N=np.asarray(d['N'])[ids];self.name=name;self.src=src;self.ids=ids;self.color=np.array(color)
 def info(self):return dict(semantic=self.name,source_object=self.src,V=len(self.P),T=len(self.I))
# Neck/upper bust diagnostic crop selects only original triangles whose
# all vertices stay within a small upper body region; no new caps/surface.
D=data['Body'];BP=np.array(D['P']);BI=np.array(D['I']);M=np.array(D['mat']);V=BP[BI]
neck=np.flatnonzero((M==1)&(V[...,2].min(1)>=1.185)&(abs(V[...,0]).max(1)<.18))
parts=[Part('Face','Face',None,[230,220,206]),Part('Face_Eye','Face_Eye',None,[230,220,206]),Part('Brow','Brow',None,[63,56,48]),Part('EyeStar','EyeStar',None,[226,228,223])]
parts += [Part('Hair_and_symmetric_trim','Body',np.concatenate([ti(i)for i in range(len(hair))if i not in [7,8,15,16,17]]),[205,189,145]),
          Part('Iris_base_negative_X','Body',ti(7),[81,145,120]),
          Part('Asymmetric_top_ornament_positive_X_74T','Body',ti(8),[132,98,158]),
          Part('Unilateral_eye_patch_candidate_positive_X_50T','Body',ti(15),[35,43,58]),
          Part('Iris_glints_negative_X','Body',np.concatenate([ti(16),ti(17)]),[225,226,217]),
          Part('Upper_bust_original_triangles','Body',neck,[208,201,186])]
counts=[len(a.I)for a in parts];off=np.cumsum([0]+counts);voff=np.cumsum([0]+[len(a.P)for a in parts]);V=np.concatenate([x.P for x in parts])
# Two explicit camera crops. Identity-detail frames the upper head/patch and
# hair ornaments; intentional lower hair crop. Complete frames all hair.
hair_head=np.concatenate([a.P for a in parts[:-1]]);bbox=[hair_head.min(0),hair_head.max(0)]
complete_target=(bbox[0]+bbox[1])/2;complete_scale=640*.82/(bbox[1][2]-bbox[0][2])
detail_target=np.array([(bbox[0][0]+bbox[1][0])/2,(bbox[0][1]+bbox[1][1])/2,1.40])
detail_scale=640*.80/max(bbox[1][0]-bbox[0][0],bbox[1][1]-bbox[0][1],.33)
W=640;bg=np.array([39,42,49])
def render(yaw,elev,variant,indices=None):
 c,s=(detail_target,detail_scale)if variant=='identity_detail'else (complete_target,complete_scale)
 a,e=np.radians([yaw,elev]);near=np.array([np.sin(a)*np.cos(e),-np.cos(a)*np.cos(e),np.sin(e)]);right=np.array([np.cos(a),np.sin(a),0]);up=np.cross(near,right);R=np.stack([right,up,near]);light=np.array([-.36,.75,.78])@R;light/=np.linalg.norm(light)
 canvas=np.zeros((W,W,3),np.float32)+bg;zbuf=np.full((W,W),-np.inf);idbuf=np.full((W,W),-1,np.int32);label=np.zeros((W,W),np.uint8)
 for j,x in enumerate(parts):
  if indices is not None and j not in indices:continue
  u=(x.P-c)@R.T;pr=np.c_[u[:,0]*s+W/2,W/2-u[:,1]*s,u[:,2]];P=x.P[x.I];fn=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]);vis=fn@near>0;shade=.48+.52*np.clip(x.N@light,0,1)
  for k in np.flatnonzero(vis):
   A,B,C=pr[x.I[k]];x0=max(0,int(math.floor(min(A[0],B[0],C[0]))));x1=min(W-1,int(math.ceil(max(A[0],B[0],C[0]))));y0=max(0,int(math.floor(min(A[1],B[1],C[1]))));y1=min(W-1,int(math.ceil(max(A[1],B[1],C[1]))))
   if x0>x1 or y0>y1:continue
   den=(B[1]-C[1])*(A[0]-C[0])+(C[0]-B[0])*(A[1]-C[1])
   if abs(den)<1e-9:continue
   xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
   f=((B[1]-C[1])*(xx-C[0])+(C[0]-B[0])*(yy-C[1]))/den;g=((C[1]-A[1])*(xx-C[0])+(A[0]-C[0])*(yy-C[1]))/den;h=1-f-g
   d=f*A[2]+g*B[2]+h*C[2];r=zbuf[y0:y1+1,x0:x1+1];hit=(f>=-1e-8)&(g>=-1e-8)&(h>=-1e-8)&(d>r)
   if not hit.any():continue
   r[hit]=d[hit];idbuf[y0:y1+1,x0:x1+1][hit]=off[j]+int(k);label[y0:y1+1,x0:x1+1][hit]=j+1
   b=f*shade[k,0]+g*shade[k,1]+h*shade[k,2];canvas[y0:y1+1,x0:x1+1][hit]=b[hit,None]*x.color
 return Image.fromarray(canvas.clip(0,255).astype(np.uint8)),zbuf.astype(np.float32),idbuf,label,dict(yaw_deg=yaw,elevation_deg=elev,R=R.tolist(),target=c.tolist(),pixel_scale_px_per_imported_m=s,orthographic_affine=np.stack([s*right,-s*up]).tolist(),orthographic_offset=(np.array([W/2,W/2])-np.stack([s*right,-s*up])@c).tolist())
def fname(y,e):
 def f(a):return ('m'if a<0 else'p')+str(abs(int(a))).zfill(3)
 return f'{f(y)}-{f(e)}'
# Nominated camera grid for feasibility; every view of same actual source
# geometry. Candidate seed must be selected before AI generation.
angles=[(0,0),(30,0),(-30,0),(45,0),(-45,0),(60,0),(-60,0),(90,0),(-90,0),(180,0),(0,25),(0,-25),(45,25),(-45,25),(45,-25),(-45,-25)]
receipt=dict(scope='Private HJT publisher source geometry with independent matte color indicators; not original game textures/shaders. Actual source fixed head/hair, intentional bust triangle crop, identity detail crops lower long hair. Exact source unknown future AI generated angles only nominal. No repository/source redistribution.',source_id='10000031',source_sha256=inv['sha256'],source_url=inv['source_url'],parts=[a.info()for a in parts],views=dict(identity_detail=[],complete_head_hair=[]))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
start=time.monotonic()
for variant,AA in [('identity_detail',angles),('complete_head_hair',[(0,0),(45,0),(-45,0),(90,0),(-90,0),(180,0)])]:
 d=p/variant;d.mkdir(exist_ok=True);tile=164;cols=4;nr=(len(AA)+cols-1)//cols;board=Image.new('RGB',(cols*tile,nr*(tile+18)+24),(23,25,31));dr=ImageDraw.Draw(board);dr.text((4,5),f'PRIVATE original geometry diagnostic | {variant}',font=font,fill='white')
 for i,(y,e) in enumerate(AA):
  im,z,tid,lab,cam=render(y,e,variant);key=fname(y,e);a=d/f'actual-{key}.png';m=d/f'semantic-{key}.png';im.save(a);Image.fromarray(lab).save(m)
  # True component raw depth+IDs evaluation-only separate from nominal photo data.
  ev=d/'eval_only';ev.mkdir(exist_ok=True);ep=ev/f'{key}.npz';np.savez_compressed(ep,depth=z,triangle_id=tid)
  ct={str(k):int((lab==k).sum())for k in range(1,len(parts)+1)};cam.update(dict(rgb=dict(path=str(a.relative_to(p)),sha256=sha(a)),visible_semantic=dict(path=str(m.relative_to(p)),sha256=sha(m)),evaluation_only_depth_id=dict(path=str(ep.relative_to(p)),sha256=sha(ep)),visible_component_pixels=ct))
  receipt['views'][variant].append(cam);print(variant,y,e,'eyepatch',ct['8'],'ornament',ct['7'],'iris',ct['6'],flush=True)
  row,col=divmod(i,cols);x=col*tile;y0=24+row*(tile+18);dr.text((x+5,y0+2),f'{y:+}°/{e:+}° | patch {ct["8"]}',font=font,fill='white');board.paste(im.resize((tile,tile),Image.Resampling.LANCZOS),(x,y0+18))
 board.save(d/'private-contact.jpg',quality=90)
# Source-only diagnostic for target identity verification.
im,z,tid,lab,cam=render(0,0,'identity_detail',indices=[7]);im.save(p/'private-eyepatch-isolated-front.png')
receipt['seconds']=time.monotonic()-start;path=p/'camera-observation-receipt.json';path.write_text(json.dumps(receipt,indent=2));print('RECEIPT',sha(path),'elapsed',receipt['seconds'])
