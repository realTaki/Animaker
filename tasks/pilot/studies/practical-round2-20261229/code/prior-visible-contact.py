"""Project actual strict edge-triangle penetration witnesses into fixed opaque depth
of the same native role. Near-front threshold2mm is diagnostic only, not a proof of
invisibility or acceptable contact. Exact actual source-assisted before/after geometry."""
from pathlib import Path
import sys,json,hashlib,collections,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from strict_crossing_gate import exact,cross_exact
from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def witness(X,Y):
 ee1=Y[:,1]-Y[:,0];ee2=Y[:,2]-Y[:,0];outs=[]
 for k in range(3):
  o=X[:,k];d=X[:,(k+1)%3]-o;h=np.cross(d,ee2);det=np.einsum('ij,ij->i',ee1,h);ok=abs(det)>1e-20
  inv=np.divide(1,det,out=np.zeros_like(det),where=ok);s=o-Y[:,0];u=inv*np.einsum('ij,ij->i',s,h);q=np.cross(s,ee1);vv=inv*np.einsum('ij,ij->i',d,q);t=inv*np.einsum('ij,ij->i',ee2,q)
  ok&=(u>1e-5)&(vv>1e-5)&(u+vv<1-1e-5)&(t>1e-5)&(t<1-1e-5);p=o+t[:,None]*d;p[~ok]=np.nan;outs.append(p)
 return outs
def contact(A,B,same=False):
 pa,fa,oa=join(A);pb,fb,ob=join(B)
 if same:
  v=exact(pa.astype(float),fa,np.ones(len(fa),bool));v=v[oa[v[:,0]]!=oa[v[:,1]]]
 else:
  lo=pa.min(0);hi=pa.max(0);nb=pb[fb];keep=(nb.max(1)>=lo).all(1)&(nb.min(1)<=hi).all(1)
  v=cross_exact(pa,fa,pb,fb,selected_b=keep)if keep.any()else np.empty((0,2),int)
 if len(v):
  X=pa[fa[v[:,0]]];Y=pb[fb[v[:,1]]];wp=np.nanmean(np.stack(witness(X,Y)+witness(Y,X)),axis=0);assert np.isfinite(wp).all()
 else:wp=np.empty((0,3))
 labels=[(A[int(oa[i])].name,B[int(ob[j])].name)for i,j in v]
 return wp,labels
roster=[0,-45,-90,180,90,45];H,W=340,300;models={'prior':D/'stage/pilot-prior-assisted.glb','repair':D/'stage/pilot-prior-repair.glb'}
report={};board=Image.new('RGB',(6*W,2*(H+25)+75),'#e9edf3');font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',22)
dd=ImageDraw.Draw(board);dd.text((9,10),'Actual strict intersection witnesses near the visible surface (red: hair/hair; yellow: hair/head; magenta: hair/garment)',font=font,fill='#263b4a')
dd.text((9,38),'Fixed opaque native depth, 2 mm tolerance. Remaining hidden/near contacts are not exempt.',font=font,fill='#263b4a')
for panel,(label,path) in enumerate(models.items()):
 g=PosedGLB(path);pp=g.parts();hair=[q for q in pp if q.name.startswith('Hair.Prior.')];head=[q for q in pp if q.name.startswith(('Head','Ear','Nose','Neck'))];gar=[q for q in pp if not q.name.startswith(('Hair.','Head','Ear','Nose','Neck','Optic','Eyebrow','Oral','Glove'))]
 sets={'interhair':contact(hair,hair,True),'head':contact(hair,head),'garment':contact(hair,gar)}
 vis={k:np.zeros(len(x[0]),bool)for k,x in sets.items()};per=[]
 p,f,o=join(pp);one=np.repeat([not q.two_sided for q in pp],[len(q.triangles)for q in pp])
 for i,yaw in enumerate(roster):
  cam=Camera([0,1.4,-.012],.62,yaw,0,(H,W));hit,bary,dep=raster(cam(p),f,cam.size,one_sided=one);im=Image.fromarray(clay(p,f,hit,cam));d=ImageDraw.Draw(im)
  row={'yaw':yaw}
  for k,c in [('interhair','#ff342f'),('head','#ffd819'),('garment','#fc28ea')]:
   q=cam(sets[k][0]);xy=np.floor(q[:,:2]).astype(int);valid=(xy[:,0]>=0)&(xy[:,0]<W)&(xy[:,1]>=0)&(xy[:,1]<H);ix=np.flatnonzero(valid);x,y=xy[ix].T
   near=(hit[y,x]>=0)&(q[ix,2]>=dep[y,x]-.002);sel=ix[near];vis[k][sel]=True;row[k]=len(sel)
   for x,y in xy[sel]:d.ellipse((x-1,y-1,x+1,y+1),fill=c)
  per.append(row);x=i*W;y=72+panel*(H+25);board.paste(im,(x,y+22));dd.text((x+5,y+2),f'{label} {yaw:+}°',font=font,fill='#263b4a')
 report[label]={'SHA':sha(path),'groups':{k:{'strictPairs':len(x[0]),'nearFrontAnyOfSix':int(vis[k].sum()),'distinctPairs':len(set(x[1])),'nearFrontDistinctPairs':len(set(t for t,v in zip(x[1],vis[k])if v)),'topNearFrontOwners':[{'a':a,'b':b,'count':n}for (a,b),n in collections.Counter(t for t,v in zip(x[1],vis[k])if v).most_common(8)]}for k,x in sets.items()},'perView':per}
 print(label,report[label],flush=True)
board.save(D/'views/actual-prior-contact-visibility.jpg',quality=93)
(D/'stage/prior-contact-visibility.json').write_text(json.dumps({'records':report,'boardSHA':sha(D/'views/actual-prior-contact-visibility.jpg'),'scope':'actual strict rest penetrating edge witness mean location, nearness within2mm of opaque actual visible native depth in six fixed cameras; not exact visibility/physical validity proof'},indent=2))
