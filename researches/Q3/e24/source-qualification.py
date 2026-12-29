"""Actual native Miku precise previously-audited physical component2; only train-camera actual opaque geometry visibility; no fitting."""
from pathlib import Path
import sys,hashlib,json,importlib.util
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion,label
import render
D=Path(__file__).resolve().parent;SRC=Path(sys.argv[1]);AUD=Path(sys.argv[2]);QA=Path(sys.argv[3]);sys.path.insert(0,str(QA))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def key(T):return tuple(sorted(tuple(np.rint(p/1e-9).astype('i8'))for p in T))
def main():
 assert sha(SRC)=='82d72018ade9ba2dcb1628ff3c9d418648441422c5fe7e0b147b61f83d924997'
 sys.argv=[sys.argv[0],str(SRC.parent),str(QA)]
 sp=importlib.util.spec_from_file_location('native_audit',AUD/'inventory.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
 g=PosedGLB(SRC);v=g.doc['extensions']['VRM']['meta'];assert v['author']=='motherpecker' and 'modification=allow'in v['otherPermissionUrl'] and 'credit=necessary'in v['otherPermissionUrl']
 P,Q,F,J,W,M,_=m.selected(g,[8,13]);V,Vw,G,rev=m.weld(P,Q,F,0.);nv,l=m.vcomp(G,len(V));sz=np.bincount(l[G[:,0]]);order=sorted(range(nv),key=lambda i:(-sz[i],float(V[l==i,0].mean())));cl=np.full(nv,-1);cl[order]=np.arange(1,nv+1);labels=cl[l[G[:,0]]];idx=labels==2;t=G[idx];u,i=np.unique(t,return_inverse=True);p=Vw[u];f=i.reshape(-1,3);assert len(f)==580 and len(p)==292;top=m.topo(p,f);assert top['Euler']==2 and top['boundary']==0
 # Exact owner mapping into full original native rest geometry, no source vertex normals/UV/mesh released to fitter.
 target={key(x)for x in Vw[G[idx]]};assert len(target)==len(f)
 parts={z.name:z for z in g.parts()};Ps=[];Fs=[];Ls=[];offset=0
 for n,k,name,src in g.surfaces():
  a=parts[name];u,iv=np.unique(a.triangles,return_inverse=True);q=a.points[u];ff=iv.reshape(-1,3);match=np.array([key(t)in target for t in q[ff]])if src['material']==13 else np.zeros(len(ff),bool);Ps.append(q);Fs.append(ff+offset);Ls.append(match.astype(int));offset+=len(q)
 H=np.vstack(Ps);I=np.vstack(Fs);owner=np.concatenate(Ls);assert owner.sum()==580 and len(I)==41926
 # Framing known from whole actual native hair bounds, only metric camera gauge; actual planned 192 train frames (1.875deg increments), held elevations excluded in this preflight.
 center=(Q.min(0)+Q.max(0))/2;span=float(2*np.linalg.norm(Q-center,axis=1).max()*1.16);S=512
 obs=D/'qualification-train';obs.mkdir(exist_ok=True);ev=D/'private-truth';ev.mkdir(exist_ok=True)
 np.savez_compressed(ev/'native-source.npz',target_P=p,target_F=f,full_P=H,full_F=I,owner=owner)
 # Opaque geometry only: preliminary rail cue board with actual visible source triangle ownership. Later colour source video must be qualified separately.
 rows=[]
 for kth in range(0,192,16):
  yaw=kth*360/192;_,cl,wi,lid,dep,face=render.render(H-center,I,yaw,0,span,S,owner=owner);mask=lid==1
  yy=np.flatnonzero(mask.any(1));count=int(mask.sum());core=binary_erosion(mask,iterations=2);L,nr=label(mask);sz2=np.bincount(L.ravel())[1:];largest=int(sz2.max())if len(sz2)else 0
  # actual observed row-run count, never infer rails behind another part. This is only a diagnostic, human reads actual contours.
  rr=[np.sum(np.diff(np.flatnonzero(mask[y]))>1)==0 for y in yy]
  cm=Image.fromarray(cl).convert('RGB');a=np.array(cm);a[mask]=np.clip(np.array([31,138,187])[None,:]*(.35+.65*cl[mask,None]/255),0,255).astype('u1')
  Image.fromarray(cl).save(obs/f'frame{kth:03d}-clay.png');Image.fromarray(a).save(obs/f'frame{kth:03d}-owner.png');Image.fromarray(mask.astype('u1')*255).save(obs/f'frame{kth:03d}-mask.png')
  rows.append({'k':kth,'yaw_deg':yaw,'actual_visible_target_px':count,'eroded_target_px':int(core.sum()),'visible_connected_2D_components':int(nr),'largest_2D_component_fraction':largest/max(count,1),'visible_y_span_px':int(yy[-1]-yy[0]+1)if len(yy)else 0,'observed_single_run_fraction':float(np.mean(rr))if rr else 0.,'opaque_source_clay_sha':sha(obs/f'frame{kth:03d}-clay.png'),'visible_owner_sha':sha(obs/f'frame{kth:03d}-owner.png'),'visible_mask_sha':sha(obs/f'frame{kth:03d}-mask.png')})
 rec={'source_sha':sha(SRC),'native_metadata':{'author':v['author'],'title':v['title'],'permission_url':v['otherPermissionUrl'],'creator_page':'https://hub.vroid.com/en/characters/6808218335561003361/models/8053247685101788409','scope':'Private local research only; underlying franchise rights distinct, no raw/derived visuals released.'},'full_native_T':len(I),'native_target_mass_ID':2,'native_target_topology':top,'strict_source_self':len(exact(p,f,np.ones(len(f),bool))),'source_private_sha':sha(ev/'native-source.npz'),'camera':{'projection':'opaque visibility orthographic qualification only, actual calibrated 192 yaw positions, pitch=0, future elevated held excluded','center':center.tolist(),'span_m':span,'resolution':S},'views':rows}
 save(D/'qualification-result-private.json',rec);print(json.dumps({'target':top,'strict':rec['strict_source_self'],'frames':[[r['k'],r['actual_visible_target_px'],r['largest_2D_component_fraction'],r['visible_y_span_px'],r['observed_single_run_fraction']]for r in rows]},indent=2))
 size=240;font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n);im=Image.new('RGB',(size*6,(size+30)*4+65),'#f5f3ee');d=ImageDraw.Draw(im);d.text((7,8),'PRIVATE: actual Miku native tail member #2; selected triangle owners in color',font=font(27),fill='#23374b');d.text((8,39),'Actual full native context, preliminary train views ONLY. Owner tint is oracle identification, not actual source RGB.',font=font(18),fill='#39485b')
 for j,r in enumerate(rows):
  for k,kind in enumerate(['clay','owner']):
   x=j%6*size;y=65+(j//6*2+k)*(size+30);a=Image.open(obs/f"frame{r['k']:03d}-{kind}.png").convert('RGB').resize((size,size));im.paste(a,(x,y));d.text((x+5,y+size+4),f"{r['yaw_deg']:.0f} deg  {r['actual_visible_target_px']} px",font=font(16),fill='#243a50')
 im.save(D/'private-source-qualification.jpg',quality=92)
if __name__=='__main__':main()
