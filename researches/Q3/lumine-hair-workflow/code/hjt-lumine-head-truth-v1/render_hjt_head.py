"""Private only. No external asset release/training. Read existing HJT FBX diagnostic arrays.
Exact original vertices/triangles/normals; subset by connected geometry, no remesh, caps or textures.
"""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json,math,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
source=Path(__import__('os').environ['ANIMAKER_LUMINE_EXTRACTED']).resolve()
out=Path(__file__).resolve().parent
data={m['name']:m for m in json.load(open(source/'private-inspection-with-normals.json'))}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def parts_exact(P,I):
 """Exact-coordinate connectivity classification only; do NOT alter source geometry/triangle indices."""
 Q,inv=np.unique(P,axis=0,return_inverse=True);F=inv[I];adj=defaultdict(set)
 for t in F:
  for i,j in zip(t,np.roll(t,-1)):
   adj[int(i)].add(int(j));adj[int(j)].add(int(i))
 seen=set();components=[]
 for i in adj:
  if i in seen:continue
  todo=[i];seen.add(i);C=[]
  while todo:
   j=todo.pop();C.append(j)
   for k in adj[j]:
    if k not in seen:seen.add(k);todo.append(k)
  C=np.asarray(C);mask=np.isin(F[:,0],C);v=Q[C]
  components.append(dict(mask=mask,V=len(C),T=int(mask.sum()),bbox=[v.min(0).tolist(),v.max(0).tolist()]))
 return sorted(components,key=lambda x:-x['V'])
class Part:
 def __init__(self,name,obj,ids,color):
  d=data[obj];T=np.asarray(d['triangles'],dtype=np.int32);ids=np.arange(len(T),dtype=np.int32) if ids is None else np.asarray(ids,dtype=np.int32)
  subset=T[ids];used=np.unique(subset)
  self.name=name;self.obj=obj;self.P=np.asarray(d['vertices'])[used];self.I=np.searchsorted(used,subset).astype(np.int32)
  self.N=np.asarray(d['sourceCornerNormals'])[ids];self.N_geom=np.asarray(d['geometricCornerNormals'])[ids]
  self.source_vertex_indices=used;self.source_triangle_indices=ids;self.color=np.array(color)
 def receipt(self):
  return dict(semantic=self.name,source_object=self.obj,vertices=len(self.P),triangles=len(self.I),bbox=[self.P.min(0).tolist(),self.P.max(0).tolist()],source_material_names=data[self.obj]['materialNames'])
B=data['Body'];P=np.asarray(B['vertices']);T=np.asarray(B['triangles']);mat=np.asarray(B['triMaterial'])
hairIDs=np.where(mat==0)[0];hairParts=parts_exact(P,T[hairIDs]);assert [p['T'] for p in hairParts[:3]]==[1702,215,156]
neckIDs=np.where(mat==1)[0];bParts=parts_exact(P,T[neckIDs]);assert bParts[8]['T']==448
bneck=neckIDs[bParts[8]['mask']]
print('neck candidate',bParts[8]['V'],bParts[8]['T'],bParts[8]['bbox'],flush=True)
# Actual connected components categorized from the existing technical diagnostic; no edits.
parts=[Part('Face','Face',None,[230,227,219]),Part('Face_Eye','Face_Eye',None,[230,227,219]),Part('Brow','Brow',None,[93,88,77]),Part('EyeStar','EyeStar',None,[158,154,143]),Part('Iris_glints_hair_material','Body',hairIDs[np.logical_or.reduce([x['mask'] for x in hairParts[3:]])],[158,154,143]),Part('Upper_body_connected_448T','Body',bneck,[230,227,219]),*[Part('Hair_'+str(j),'Body',hairIDs[x['mask']],[200,196,185]) for j,x in enumerate(hairParts[:3])]]
assert sum(len(x.I) for x in parts[6:])==2073
v=np.concatenate([x.P for x in parts]);target=(v.min(0)+v.max(0))/2;W=H=640;scale=W*.83/np.ptp(v[:,2])
bg=np.array([41,44,51]);print('target',target,'scale',scale,flush=True)
offsets=np.cumsum([0]+[len(p.I) for p in parts]);voff=np.cumsum([0]+[len(p.P) for p in parts])
def render(pids,yaw,elev=0,wire=False,normals='source',two_sided=False,lightvar=None,semantic=False,size=640):
  # Identical framing, orbit, camera-space illumination coefficients as independent CC0 protocol.
  a,e=np.radians([yaw,elev]);h=np.array([np.sin(a),-np.cos(a),0.])
  near=np.cos(e)*h+np.array([0,0,np.sin(e)]);right=np.array([np.cos(a),np.sin(a),0.]);up=np.cross(near,right)
  R=np.stack([right,up,near]);t=-R@target;s=scale*size/640
  lightvec=np.asarray(lightvar or [-.36,.75,.78]);light=lightvec@R;light/=np.linalg.norm(light)
  canvas=np.zeros((size,size,3),np.float32)+bg;zbuf=np.full((size,size),-np.inf);idbuf=np.full((size,size),-1,np.int32);label=np.zeros((size,size),np.uint8);groups=[]
  semantic_color=[[212,172,128],[115,211,232],[73,67,53],[244,223,140],[183,132,205],[181,177,167],[209,197,132],[190,161,218],[167,219,145]]
  for j in pids:
   x=parts[j];q0=(x.P-target)@R.T;q=np.c_[q0[:,0]*s+size/2,size/2-q0[:,1]*s,q0[:,2]]
   Ts=q[x.I];orig=x.P[x.I];fn=np.cross(orig[:,1]-orig[:,0],orig[:,2]-orig[:,0]);visible=fn@near>0.
   N=x.N if normals=='source' else x.N_geom;d=N@light
   if two_sided:d=np.where(visible[:,None],d,-d)
   c=(.48+.52*np.clip(d,0,1))
   base=np.asarray(semantic_color[j] if semantic else x.color)
   for k,(A,B,C) in enumerate(Ts):
    if not two_sided and not visible[k]:continue
    x0=max(0,int(math.floor(min(A[0],B[0],C[0]))));x1=min(size-1,int(math.ceil(max(A[0],B[0],C[0]))))
    y0=max(0,int(math.floor(min(A[1],B[1],C[1]))));y1=min(size-1,int(math.ceil(max(A[1],B[1],C[1]))))
    if x0>x1 or y0>y1:continue
    den=(B[1]-C[1])*(A[0]-C[0])+(C[0]-B[0])*(A[1]-C[1])
    if abs(den)<1e-9:continue
    xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
    u=((B[1]-C[1])*(xx-C[0])+(C[0]-B[0])*(yy-C[1]))/den;v=((C[1]-A[1])*(xx-C[0])+(A[0]-C[0])*(yy-C[1]))/den;w=1-u-v
    z=u*A[2]+v*B[2]+w*C[2];region=zbuf[y0:y1+1,x0:x1+1];hit=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(z>region)
    if not hit.any():continue
    region[hit]=z[hit];idbuf[y0:y1+1,x0:x1+1][hit]=offsets[j]+k;label[y0:y1+1,x0:x1+1][hit]=j+1
    brightness=u*c[k,0]+v*c[k,1]+w*c[k,2];canvas[y0:y1+1,x0:x1+1][hit]=brightness[hit,None]*base
   if wire:groups.append((q,x.I[visible] if not two_sided else x.I))
  if wire:
   for q,I in groups:
    E=np.unique(np.sort(np.concatenate([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]]),axis=1),axis=0)
    for i,j in E:
     A,B=q[i],q[j];n=max(2,int(np.linalg.norm(A[:2]-B[:2])*2)+1);f=np.linspace(0,1,n)[:,None];p=A+f*(B-A)
     ix=np.floor(p[:,0]).astype(int);iy=np.floor(p[:,1]).astype(int)
     ok=(ix>=0)&(ix<size)&(iy>=0)&(iy<size);ix=ix[ok];iy=iy[ok]
     zz=p[ok,2];vis=np.isfinite(zbuf[iy,ix])&(zz>=zbuf[iy,ix]-.85/s)
     canvas[iy[vis],ix[vis]]=np.array([50,57,65])
  return Image.fromarray(canvas.clip(0,255).astype(np.uint8)),zbuf.astype(np.float32),idbuf,label,dict(yaw_deg=yaw,elevation_deg=elev,right=right.tolist(),up=up.tolist(),toward_camera=near.tolist(),view_rotation_R=R.tolist(),view_translation_t=t.tolist(),orthographic_affine_2x3=np.stack([s*right,-s*up]).tolist(),orthographic_offset_px=(np.array([size/2,size/2])-np.stack([s*right,-s*up])@target).tolist())
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
def contact(name,rows,angles,size=240):
 left=180;board=Image.new('RGB',(left+len(angles)*size,42+len(rows)*size),(22,24,29));draw=ImageDraw.Draw(board)
 for i,(a,e) in enumerate(angles):draw.text((left+i*size+8,14),f'{a:+g}° / {e:+g}°',fill=(239,240,241),font=font)
 for j,(lab,ids,opts) in enumerate(rows):
  draw.multiline_text((8,42+j*size+45),lab,fill=(239,240,241),font=font,spacing=5)
  for i,(a,e) in enumerate(angles):
   im,_,_,_,_=render(ids,a,e,size=size,**opts);board.paste(im,(left+i*size,42+j*size))
 board.save(out/name,quality=92)
contact('actual-isolation.jpg',[('Face alone\nopen shell',[0],dict(wire=True)),('Eye region\nreal patch',[1,2,3,4],dict(semantic=True,wire=True)),('448T upper body\nneck candidate',[5],dict(wire=True)),('3 hair islands\n2073T',[6,7,8],dict(semantic=True,wire=True)),('Full head subset\nno ornaments',list(range(9)),dict(semantic=True))],[(0,0),(45,0),(90,0),(180,0)],230)
# Source arrays existing privately; triangle subsets retain exact coordinates and winding. Evaluation only.
sourcePI=out/'private-head-subset-source-PI.npz'
np.savez_compressed(sourcePI,P=v,I=np.concatenate([x.I+voff[j] for j,x in enumerate(parts)]),N=np.concatenate([x.N for x in parts]),triangle_part=np.concatenate([np.full(len(x.I),j+1,np.uint8) for j,x in enumerate(parts)]),triangle_source_index=np.concatenate([x.source_triangle_indices for x in parts]),vertex_part=np.concatenate([np.full(len(x.P),j+1,np.uint8) for j,x in enumerate(parts)]),vertex_source_index=np.concatenate([x.source_vertex_indices for x in parts]),part_name=np.asarray([x.name for x in parts]),source_object_name=np.asarray([x.obj for x in parts]),triangle_offsets=offsets,vertex_offsets=voff,target=target,scale=scale)
groups={'fit_horizontal':[(0,0),(45,0),(90,0),(-45,0),(-90,0),(180,0)],'fit_mixed':[(0,25),(45,-25),(90,25),(180,-25),(-90,25),(-45,-25)],'held_yaw':[(x,0) for x in [22.5,-22.5,67.5,-67.5,112.5,-112.5,157.5,-157.5,30,-30]],'held_elevation':[(22.5,-15)]}
meta=dict(scope='Private noncommercial technical observation of preexisting HJT source supplied through public archive. Game publisher asset, not open source nor Animaker asset/training/export. Head/face/hair subset only; excludes body/clothes, hair ornaments and hidden absent rear cranium. No fabricated closure or surface modification. Single-sided original geometry target. No in-game shader or textures.',source_url='https://hjtstudio.com/gi/10000007',source_attribution='https://hjtstudio.com/sources',source_sha256=sha(source/'Lumine-default-mesh.fbx'),source_corner_normal_arrays_sha256=sha(source/'private-inspection-with-normals.json'),size=[W,H],target=target.tolist(),unit='metres (Blender importer world)',front='-Y',up='+Z',ortho_width_m=W/scale,pixel_scale_px_per_m=scale,illumination='same CC0 mathematical protocol camera-space right/up/towards coefficients [-0.36,+0.75,+0.78] normalized, .48+.52 diffuse, source authored corner normals, uniform matte colors only; no game texture/material reconstruction.',parts=[x.receipt() for x in parts],private_source_geometry=dict(file=sourcePI.name,sha256=sha(sourcePI),triangle_id_definition='0-based global triangle ID; part ID=1..9; source_object and source_triangle_index mapping preserved, original unsmoothed mesh',vertex_count=int(len(v)),triangle_count=int(offsets[-1])),visible_evaluation='Use only original visible triangle-ID/depth samples at observed views or held cameras; no volumetric mesh IoU and no nearest surface against absent rear cranium; face shell is open and intentionally layered. Actual skin/external benchmark must avoid interiors/backfaces and distinguish components. Depth +towards-camera in metres relative target. No off-head/clothing/ornament geometry included. Bare face means FACE/EYE/BROW/iris/neck subset displayed without hair; not a closed bald skull.',variant_definitions={'face_bare':list(range(6)),'head_hair':list(range(9))},groups={})
def slug(x):return ('m' if x<0 else 'p')+('%03d'%abs(x) if float(abs(x)).is_integer() else '%05.1f'%abs(x)).replace('.','d')
for group,angles in groups.items():
 d=out/group;d.mkdir(exist_ok=True);meta['groups'][group]={}
 for variant,pids in meta['variant_definitions'].items():
  vd=d/variant;vd.mkdir(exist_ok=True);meta['groups'][group][variant]=[]
  thumb=240;cols=3 if len(angles)<=6 else 5;rows=(len(angles)+cols-1)//cols
  board=Image.new('RGB',(cols*thumb,rows*(thumb+30)+38),(22,24,29));dr=ImageDraw.Draw(board);dr.text((10,8),f'PRIVATE source technical truth / {group} / {variant}',font=font,fill=(236,240,245))
  start=time.monotonic()
  for j,(a,e) in enumerate(angles):
   name=slug(a)+'-e'+slug(e);im,z,idbuf,lab,receipt=render(pids,a,e)
   # z finite only genuine visible front-facing surface; source mesh left open, no filled mask.
   files=dict(image=vd/f'truth-{name}.png',mask=vd/f'mask-{name}.png',visible=vd/f'visible-{name}.npz')
   im.save(files['image']);mask=np.isfinite(z);Image.fromarray(np.uint8(mask)*255).save(files['mask'])
   np.savez_compressed(files['visible'],depth=z,triangle_id=idbuf,semantic_part=lab)
   ys,xs=np.where(mask);receipt.update(dict(files={k:dict(path=str(f.relative_to(out)),sha256=sha(f)) for k,f in files.items()},area_pixels=int(mask.sum()),mask_bbox_xyxy=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())],touch_border=bool(xs.min()==0 or ys.min()==0 or xs.max()==W-1 or ys.max()==H-1),visible_part_pixel_counts={str(i):int((lab==i).sum()) for i in np.unique(lab)},visible_unique_triangles=int(len(np.unique(idbuf[mask])))))
   meta['groups'][group][variant].append(receipt)
   x=j%cols*thumb;y=38+j//cols*(thumb+30);dr.text((x+8,y+3),f'yaw {a:+g}° / elev {e:+g}°',font=font,fill=(236,240,245));board.paste(im.resize((thumb,thumb),Image.Resampling.LANCZOS),(x,y+30))
  board.save(vd/'truth-grid.jpg',quality=92);print(group,variant,len(angles),'elapsed',round(time.monotonic()-start,2),flush=True)
  (out/'camera-and-source-receipt.json').write_text(json.dumps(meta,indent=2))
# Independent multi-light normal technical check, without copied shaders.
contact('actual-normal-and-light-controls.jpg',[('Source normals\nfull actual head',list(range(9)),dict()),('Naive normals\nsame geometry',list(range(9)),dict(normals='geometric')),('Source normals\nopposite light',list(range(9)),dict(lightvar=[.7,.6,.2])),('Source normals\nprofile light',list(range(9)),dict(lightvar=[-.9,.2,.1]))],[(0,0),(45,0),(90,0)],260)
print('complete')
