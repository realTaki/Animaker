"""Ordinary fixed GLB for the original visible Manju native face study. Main
skin/collar and inner eye patch share exact P/N boundary; no duplicate collar
layer. No source RGB baked, no camera correction, no ears/rear/neck or rig.
"""
from pathlib import Path
import io,struct,json,hashlib,argparse
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;ap=argparse.ArgumentParser();ap.add_argument('--fit',choices=['manual','hrnet']);args=ap.parse_args();prefix='fit-'+args.fit+'-' if args.fit else '';d=np.load(D/(prefix+'aperture.npz'));base=np.load(D/('fit-'+args.fit+'.npz' if args.fit else 'front.npz'));P=d['P'].astype('float32');F=[d[k].astype('uint32')for k in ('S','C','E0','E1')];param=base['params'] if args.fit else np.zeros(14)
def norm(p,i):
 t=p[i].astype(float);v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros_like(p,dtype=float)
 for j in range(3):np.add.at(n,i[:,j],v)
 l=np.linalg.norm(n,axis=1);n[l>1e-12]/=l[l>1e-12,None];n[l<=1e-12]=[0,0,1];return n.astype('float32')
N=norm(P,np.vstack(F));oldN=norm(base['P'],base['F']);protected=np.unique(F[0]);N[protected]=oldN[protected]
assert np.array_equal(N[protected],oldN[protected])
# Procedural local fixed intrinsic pigments, artist-selected palette from
# source observation. Skin pigments only for this appearance proof: brows
# and mouth are not yet physical/lip animated meshes.
def bez(a,b,c,d):
 t=np.linspace(0,1,150);return np.c_[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]@np.array([a,b,c,d])
def blend(rgb,col,w):
 w=np.clip(w,0,1)[...,None];return rgb*(1-w)+np.asarray(col)*w
def inside_poly(x,y,poly):
 r=np.zeros(x.shape,bool)
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  if a[1]==b[1]:continue
  r^=((a[1]>y)!=(b[1]>y))&(x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
 return r
# anatomically defined contour, mirrored left/right.
UP=base['upperControls'] if args.fit else np.array([[.085,.342],[.145,.416],[.260,.424],[.313,.374]]);upper=bez(*UP);xlo,xhi=UP[0,0],UP[-1,0]
# Use exact fitted aperture controls, keep iris size unchanged.
def transform(a):
 a=a.copy();a[:,0]=.2+(a[:,0]-.2)*(1+param[2])+param[0];a[:,1]=.345+(a[:,1]-.345)*(1+param[3])+param[1]+param[4]*(a[:,0]-.2);return a
size=1024;y,x=np.indices((size,size));X=abs(.9*x/(size-1)-.45);Y=1-y/(size-1)
rgb=np.zeros((size,size,3),float);rgb[:]=[250,217,201]
rgb=blend(rgb,[238,156,151],.33*np.exp(-((X-.19)/.09)**2-((Y-.245)/.041)**2))
rgb=blend(rgb,[240,168,154],.45*np.exp(-(X/.033)**2-((Y-(.235+param[7]))/.032)**2))
# Thin upper lash skin pigment directly adjacent to physical aperture.
uy=np.interp(X,upper[:,0],upper[:,1]);dY=Y-uy;rng=(X>=xlo)&(X<=xhi)
w=.005+.011*np.sin(np.clip((X-xlo)/(xhi-xlo),0,1)*np.pi)
rgb=blend(rgb,[54,27,31],rng*np.clip((w-dY)/.0028,0,1)*(dY>=-.0028))
wing=np.array([[.285,.381],[.311,.386],[.372,.401],[.337,.375],[.300,.363]])
rgb=blend(rgb,[54,27,31],inside_poly(X,Y,transform(wing)))
# Original source brow arc, with slender sharp tips.
b=bez([.108,.556],[.167,.572],[.258,.562],[.322,.525]);by=np.interp(X,b[:,0],b[:,1]);wid=.001+.006*np.sin(np.clip((X-.108)/.214,0,1)*np.pi)**.7
rgb=blend(rgb,[90,48,40],((X>=.108)&(X<=.322))*np.clip((wid-abs(Y-by))/.0025,0,1))
# Neutral fixed tiny mouth line at source f0 y~275, not a 3D oral cavity.
my=.114+param[10]+.002*np.exp(-(X/.013)**2);mx=.019*(1+param[9]);wid=.0012*np.maximum(0,1-(X/mx)**2)
rgb=blend(rgb,[137,79,75],np.clip((wid-abs(Y-my))/.001,0,1)*(X<=mx))
def png(rgb):
 b=io.BytesIO();Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(b,format='PNG');return b.getvalue()
skin=png(rgb)
size=512;y,x=np.indices((size,size));X=.07+.26*x/(size-1);Y=.43-.20*y/(size-1)
r=np.sqrt(((X-(.173+param[0]))/.060)**2+((Y-(.3306+param[1]))/.078)**2);iris=np.clip((1-r)/.018,0,1)
rgb=np.zeros((size,size,3),float);rgb[:]=[247,235,236]
tone=np.clip(((.365+param[1])-Y)/.10,0,1);c=np.stack([151+65*tone,35+23*tone,73+31*tone],axis=-1)
rgb=blend(rgb,c,iris);rgb=blend(rgb,[71,21,42],iris*np.clip((r-.9)/.1,0,1))
pupil=np.sqrt(((X-(.176+param[0]))/.0185)**2+((Y-(.353+param[1]))/.043)**2);rgb=blend(rgb,[59,20,32],iris*np.clip((1-pupil)/.08,0,1))
g=np.sqrt(((X-(.181+param[0]))/.023)**2+((Y-(.289+param[1]))/.019)**2);rgb=blend(rgb,[246,135,161],iris*np.clip((1-g)/.24,0,1))
g=np.sqrt(((X-(.146+param[0]))/.011)**2+((Y-(.337+param[1]))/.009)**2);rgb=blend(rgb,[255,244,240],iris*np.clip((1-g)/.18,0,1))
uy=np.interp(X,upper[:,0],upper[:,1]);w=.005+.011*np.sin(np.clip((X-xlo)/(xhi-xlo),0,1)*np.pi);dist=uy-Y;rgb=blend(rgb,[54,27,31],((X>=xlo)&(X<=xhi))*np.clip((w-dist)/.003,0,1)*(dist>=-.003))
optics=png(rgb)
buf=bytearray();acc=[];views=[];mesh=[];nodes=[]
def put(x,typ,ct,target):
 offset=len(buf);buf.extend(x.tobytes());views.append({'buffer':0,'byteOffset':offset,'byteLength':x.nbytes,'target':target});n={'SCALAR':1,'VEC2':2,'VEC3':3}[typ];q=x.reshape(-1,n);acc.append({'bufferView':len(views)-1,'componentType':ct,'count':len(q),'type':typ,'min':q.min(0).tolist(),'max':q.max(0).tolist()});buf.extend(b'\0'*((-len(buf))%4));return len(acc)-1
for j,(name,i) in enumerate(zip(['native_main_skin_and_common_collar','native_inner_eye_skin','native_R_shallow_optic','native_L_shallow_optic'],F)):
 ix=np.unique(i);mp=np.full(len(P),-1,int);mp[ix]=np.arange(len(ix));p=P[ix];n=N[ix];i=mp[i].astype('uint32')
 uv=np.c_[(p[:,0]+.45)/.9,1-p[:,1]].astype('float32') if j<2 else np.c_[(abs(p[:,0])-.07)/.26,(.43-p[:,1])/.20].astype('float32')
 if j<2:uv=np.clip(uv,0,1)
 assert uv.min()>=0 and uv.max()<=1
 at={'POSITION':put(p,'VEC3',5126,34962),'NORMAL':put(n,'VEC3',5126,34962),'TEXCOORD_0':put(uv,'VEC2',5126,34962)}
 pr={'attributes':at,'indices':put(i,'SCALAR',5125,34963),'mode':4,'material':int(j>=2)};mesh.append({'name':name,'primitives':[pr]});nodes.append({'name':name,'mesh':len(mesh)-1})
images=[]
for v in [skin,optics]:
 off=len(buf);buf.extend(v);views.append({'buffer':0,'byteOffset':off,'byteLength':len(v)});buf.extend(b'\0'*((-len(buf))%4));images.append({'bufferView':len(views)-1,'mimeType':'image/png'})
g={'asset':{'version':'2.0','generator':'Animake original Manju native front-shell semantic face study; H-normalized units; no rear/rig'},
'scenes':[{'nodes':list(range(4))}],'scene':0,'nodes':nodes,'meshes':mesh,'accessors':acc,'bufferViews':views,'buffers':[{'byteLength':len(buf)}],
'materials':[{'name':'fixed intrinsic face pigment study','pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':0,'roughnessFactor':1}},{'name':'fixed intrinsic shallow optics','pbrMetallicRoughness':{'baseColorTexture':{'index':1},'metallicFactor':0,'roughnessFactor':.92}}],
'images':images,'textures':[{'source':i,'sampler':0}for i in range(2)],'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}]}
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4);o=D/(prefix+'native-face.glb');o.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(buf),0x004e4942)+buf)
print(hashlib.sha256(o.read_bytes()).hexdigest())
