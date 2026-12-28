"""Direct actual standard GLB raster: fixed true geometry, common source
orthographic cameras and world lighting; real visible low quad edges on source.
No texture fitting, no per-view model transform."""
from pathlib import Path
import os,json,hashlib,importlib.util
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion,binary_fill_holes,distance_transform_edt,binary_dilation
D=Path(__file__).parent;S=Path(os.environ.get('MANJU_SOURCE_STUDY','/workspace/animaker-manju-model62/dist/manju-study'));B=Path(os.environ.get('MANJU_B_GLB','/workspace/animake-q2-e13-manju62/B-modular-bare.glb'))
spec=importlib.util.spec_from_file_location('actual','direct-physical.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
spec=importlib.util.spec_from_file_location('source','source-observe.py');o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(B)=='5d2194ba3e235759cd160bf95c5d1cf03f1a4d6d9d6746198646db43b24b4610'
C=json.loads((D/'cameras.json').read_text());W,H=310,360
def pbr_binary(path):
 j,arr=m.glb(path);P=[];T=[];N=[];names=[];off=0
 for node in j['nodes']:
  assert not any(k in node for k in ('matrix','scale','translation','rotation','skin'))
  for pr in j['meshes'][node['mesh']]['primitives']:
   p=arr(pr['attributes']['POSITION']).astype(float);n=arr(pr['attributes']['NORMAL']).astype(float);f=arr(pr['indices']).reshape(-1,3).astype(int)+off
   P.append(p);T.append(f);N.append(n);names.extend([node['name']]*len(f));off+=len(p)
 return np.vstack(P),np.vstack(T),np.vstack(N),np.asarray(names)
def u(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def project(p,r):
 a=np.deg2rad(r['yaw']);co,si=np.cos(a),np.sin(a);view=np.array([si,0,co]);xy=np.c_[r['centerX']+264*(p[:,0]*co-p[:,2]*si),180+264*(r['centerY']-p[:,1])]
 return xy,p@view,view
def raster(P,F,N,r):
 xy,z,v=project(P,r);depth=np.full((H,W),-np.inf);nrm=np.zeros((H,W,3));fid=np.full((H,W),-1,int)
 fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);area=fn@v
 for i,f in enumerate(F):
  if area[i]<=0:continue
  t=xy[f];a,b,c=t;v0=b-a;v1=c-a;den=v0[0]*v1[1]-v0[1]*v1[0]
  if abs(den)<1e-12:continue
  lo=np.maximum(np.floor(t.min(0)).astype(int),[0,0]);hi=np.minimum(np.ceil(t.max(0)).astype(int),[W-1,H-1])
  if (hi<lo).any():continue
  gx,gy=np.meshgrid(np.arange(lo[0],hi[0]+1)+.5,np.arange(lo[1],hi[1]+1)+.5);dx=gx-a[0];dy=gy-a[1]
  ub=(dx*v1[1]-dy*v1[0])/den;uc=(v0[0]*dy-v0[1]*dx)/den;wa=1-ub-uc
  d=wa*z[f[0]]+ub*z[f[1]]+uc*z[f[2]]
  sl=(slice(lo[1],hi[1]+1),slice(lo[0],hi[0]+1));cur=depth[sl];good=(wa>=-1e-8)&(ub>=-1e-8)&(uc>=-1e-8)&(d>cur)
  if not good.any():continue
  cur[good]=d[good];nrm[sl][good]=wa[good,None]*N[f[0]]+ub[good,None]*N[f[1]]+uc[good,None]*N[f[2]];fid[sl][good]=i
 seen=np.isfinite(depth);norm=u(nrm[seen]);key=u(np.array([.55,.83,1.]));fill=u(np.array([-.85,.25,.64]));back=u(np.array([.15,.8,-.9]))
 l=.52+.42*np.maximum(0,norm@key)+.16*np.maximum(0,norm@fill)+.13*np.maximum(0,norm@back)
 clay=np.full((H,W,3),[236,232,226],np.uint8);clay[seen]=np.clip(l[:,None]*np.array([218,205,191]),0,255).astype(np.uint8)
 return clay,seen,depth,fid
def wire(P,Q,depth,r):
 xy,z,v=project(P,r);mask=np.zeros((H,W),bool)
 e=np.unique(np.sort(np.vstack([Q[:,[i,(i+1)%4]]for i in range(4)]),axis=1),axis=0)
 for a,b in e:
  d=xy[b]-xy[a];n=max(2,int(np.linalg.norm(d)*4)+1);s=np.linspace(0,1,n);p=xy[a]+s[:,None]*d;zz=z[a]+s*(z[b]-z[a]);x=np.floor(p[:,0]).astype(int);y=np.floor(p[:,1]).astype(int);v=(x>=0)&(x<W)&(y>=0)&(y<H)
  x=x[v];y=y[v];zz=zz[v]
  # Only the true visible same-cage depth, tolerance ~0.8px at edge.
  vis=zz>=depth[y,x]-.003;mask[y[vis],x[vis]]=True
 return mask
def allowed(f):
 valid=np.ones((H,W),bool);valid[:25]=False;valid[299:]=False # conservative collar removal within prelock y25..308.
 # Source ear omissions explicitly fixed before evaluation; only source
 # regions approximately containing outer ear contours excluded.
 rect={0:[(37,192,83,250),(224,192,273,250)],45:[(35,187,108,251)],115:[(42,182,103,252)],138:[(37,190,85,251),(223,190,272,251)],210:[(35,185,98,251),(215,185,275,251)]}
 for x,y,X,Y in rect.get(f,[]):valid[y:Y,x:X]=False
 return valid,rect.get(f,[])
def edge(m):return m&~binary_erosion(m)
def metrics(src,actual,valid):
 a=edge(src)&valid;b=edge(actual)&valid;assert a.any()and b.any()
 d0=distance_transform_edt(~b)[a];d1=distance_transform_edt(~a)[b]
 return {'iouObservedROI':float(np.sum(src&actual&valid)/np.sum((src|actual)&valid)),'symmetricContourPx':float((d0.mean()+d1.mean())/2),'p95SourceToActualPx':float(np.percentile(d0,95)),'sourceAndActualEdgePx':[int(a.sum()),int(b.sum())]}
def render_frames(FRAMES):
 pl,fl,nl,_=pbr_binary(D/'native-low.glb');pe,fe,ne,_=pbr_binary(D/'native-cc1.glb');pb,fb,nb,lab=pbr_binary(B)
 q=np.array(json.loads((D/'low-cage.json').read_text())['quads'],int)
 assert np.array_equal(fl,q[:,[0,1,2,0,2,3]].reshape(-1,3))
 rows=[[]for _ in range(5)];recs=[]
 for f in FRAMES:
  r=C['frames'][str(f)];rgb,mp=o.paths(f);src=np.asarray(Image.open(rgb).convert('RGB'));mask=np.asarray(Image.open(mp).convert('L'))>127
  valid,rect=allowed(f)
  low,lowmask,ld,_=raster(pl,fl,nl,r);ev,emask,ed,_=raster(pe,fe,ne,r)
  base,bfull,bd,bid=raster(pb,fb,nb,r)
  # Omit physically separate ear faces from comparator's foreground mask,
  # preserving incomparable ear region as unknown in shared source ROI.
  # Original B real complete clay still shown for context.
  noear=~np.isin(lab,['ear_R','ear_L']);_,bmask,_,_=raster(pb,fb[noear],nb,r)
  bmask=binary_fill_holes(bmask);emask=binary_fill_holes(emask)
  wm=wire(pl,q,ld,r)
  over=(src*.76+255*.24).astype(np.uint8);over[wm]=[9,142,213]
  co=(src*.52+255*.48).astype(np.uint8)
  # Thin color contours of actual upper source and both actual model masks
  # without inserting artificial validity-region edges.
  co[binary_dilation(edge(mask)&valid)]=[233,40,44];co[edge(bmask)&valid]=[228,160,0];co[binary_dilation(edge(emask)&valid)]=[0,182,210]
  for i,v in enumerate([src,base,over,ev,co]):rows[i].append(Image.fromarray(v))
  rec={'frame':f,'historicalYawPriorDegrees':r['yaw'],'sourceRGBSHA':sha(rgb),'sourceMaskSHA':sha(mp),'earUnscoredRectanglesXYXY':rect,'sourceROI':'y25..298 and fixed rectangles excluded; no source outer ear fit','B':metrics(mask,bmask,valid),'candidate':metrics(mask,emask,valid),'actualLowVisibleWirePixels':int(wm.sum()),'actualEvaluatedMaskPixels':int(emask.sum()),'actualBMaskPixels':int(bmask.sum())}
  # Actual observed macro width at crown, forehead, lower region on front f0,
  # and side front/posterior support. No point tracking assumed.
  if f in [0,86,138,176]:
   p=[]
   for Y in [.85,.64,.52,.40,.28,.20,.14,.08,.045]:
    y=int(round(180+264*(r['centerY']-Y)));dat={}
    for k,a in [('source',mask),('B',bmask),('candidate',emask)]:
     xs=np.flatnonzero(a[y]);dat[k]=[float((xs[0]-r['centerX'])/264),float((xs[-1]-r['centerX'])/264)] if len(xs) else None
    p.append({'heightH':Y,'row':y,'supportH':dat})
   rec['actualRowSupportH']=p
  recs.append(rec)
  print(f,rec['B']['symmetricContourPx'],rec['candidate']['symmetricContourPx'],flush=True)
 return rows,recs
def board(rows,frames,title,file):
 cap=78;gap=34;width=len(frames)*W;height=cap+len(rows)*(H+gap)+45
 im=Image.new('RGB',(width,height),'#f8f6f0');d=ImageDraw.Draw(im)
 font=lambda s:ImageFont.load_default(size=s)
 d.text((10,9),title,font=font(30),fill='#12263e')
 for j,f in enumerate(frames):d.text((j*W+12,51),f'f{f:03} | yaw {C["frames"][str(f)]["yaw"]:+.1f}',font=font(22),fill='#12263e')
 labels=['Actual user design reference (source)','B original actual anatomical carrier in common clay (ears visible)','Actual original low quad cage visible edges on source (first and only cage)','New evaluated CC1 clay (actual portable mesh; no facial openings/ears)','Actual outer contours: source red / B yellow / new cyan (valid ROI)']
 for i,tiles in enumerate(rows):
  y=cap+i*(H+gap);d.text((10,y+2),labels[i],font=font(22),fill='#12263e')
  for j,t in enumerate(tiles):im.paste(t,(j*W,y+gap))
 d.text((10,height-34),'Fixed approximate registered source cameras; no true source 3D; actual GLB geometry depth-tested. No art acceptance.',font=font(19),fill='#12263e')
 im.save(D/file,quality=89,subsampling=0)
if __name__=='__main__':
 FR=[0,45,86,115,138,176]
 rows,r=render_frames(FR);board(rows,FR,'Manju original connected carrier: first-pass real source / wire / clay','source-cage-clay-board.jpg')
 F=[76,210];rows,rr=render_frames(F);board(rows,F,'Same-video regression (fixed camera, no refit)','regression-source-board.jpg')
 result={'sourceCameraSHA256':sha(D/'cameras.json'),'oldBSHA256':sha(B),'actualLowSHA256':sha(D/'native-low.glb'),'actualCC1SHA256':sha(D/'native-cc1.glb'),'actualRequiredViews':r,'actualSameVideoRegression':rr,'boardSHA256':sha(D/'source-cage-clay-board.jpg'),'regressionBoardSHA256':sha(D/'regression-source-board.jpg'),'renderer':'Direct actual standard GLB POSITION/INDEX/NORMAL readback; orthographic projection and camera-near positive depth, front cull, interpolated physical normal clay under same world lights. Real depth-tested original low QUAD edges (not triangulation diagonals). No browser or texture. Conservative collar remove y299..308 before evaluation; rect masks source outer ears not modeled and B omitted same parts from metrics. Actual source images not translated or warped.','scope':'Historical role comparison (not randomized). Both masks filled only internal holes; same observable ROI. Regression exact old source frames not new blind.'}
 (D/'actual-comparison-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
