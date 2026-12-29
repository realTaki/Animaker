"""Source-neutral geometry and original sparse shape row metadata only. No selected shape displacement extraction."""
from pathlib import Path
import sys,zipfile,hashlib,json,collections,numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from io import BytesIO
import os
R=Path(os.environ['ANIMAKE_Q9E59_REPO']);S=Path(os.environ['ANIMAKE_Q9E59_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q9E59_DEPS'],str(R)]
from donor_probe import FBX,text,properties,polies,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda b:hashlib.sha256(b).hexdigest()
KEYS=('hairpin_off','legling_OFF');HELD=(0,-30,30,-75,75,-135,135,180);N=512
FULL_CENTER=(0,.77,.025);FULL_SPAN=1.66
def wr(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def hashfile(p):return sha(Path(p).read_bytes())
def canonical(a):return sha(np.ascontiguousarray(a).tobytes())
def source_bytes():
 with zipfile.ZipFile(Z)as z:
  raw=z.read(next(n for n in z.namelist()if n.endswith('/Q_akane.fbx')));tex=z.read(next(n for n in z.namelist()if n.endswith('/EX3_Q.png')))
 assert sha(raw)=='0f625216aab80d18de6b9f54672cc6ed834956bd95037e499e67c270bb38579b'
 assert sha(tex)=='1d9299fda1a2922ce3d6eb77f6d4113cfc4fbe53716dd2e7abef04c91f40594c'
 return raw,tex
def load_neutral(raw):
 fb=FBX(raw);objs={x.props[0]:x for x in fb.tree('Objects').kids if x.props and isinstance(x.props[0],int)}
 inc=collections.defaultdict(list);out=collections.defaultdict(list)
 for n in fb.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):
   a,b=n.props[1:3];inc[b].append(a);out[a].append(b)
 def kids(k,name,sub=None):return [objs[i]for i in inc[k]if i in objs and objs[i].name==name and(sub is None or text(objs[i].props[2])==sub)]
 result={}
 for i,g in objs.items():
  if g.name!='Geometry'or text(g.props[2])!='Mesh':continue
  m=[objs[k]for k in out[i]if k in objs and objs[k].name=='Model'][0];name=text(m.props[1]);assert name in ('Body','clothes')
  p=properties(m);assert not any(k in p for k in ('GeometricTranslation','GeometricRotation','GeometricScaling','PreRotation','PostRotation'))
  rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);scale=np.array(p.get('Lcl Scaling',[1,1,1]));translation=np.array(p.get('Lcl Translation',[0,0,0]))
  P=rot.apply(g.value('Vertices').reshape(-1,3)*scale)+translation;F=polies(g.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
  uv=g.first('LayerElementUV');U=uv.value('UV').reshape(-1,2);UI=uv.value('UVIndex')
  if UI is None:UI=np.arange(sum(map(len,F)))
  U=U[UI].reshape(-1,2);start=np.r_[0,np.cumsum([len(q)for q in F])[:-1]]
  TU=np.array([[U[o],U[o+j],U[o+j+1]]for q,o in zip(F,start)for j in range(1,len(q)-1)])
  nl=g.first('LayerElementNormal');NN=nl.value('Normals').reshape(-1,3);NI=nl.value('NormalsIndex')
  if NI is None:NI=np.arange(sum(map(len,F)))
  N=None
  if text(nl.value('MappingInformationType'))=='ByPolygonVertex'and len(NI)==sum(map(len,F)):
   NN=rot.apply(NN[NI]/scale);N=np.array([[NN[o],NN[o+j],NN[o+j+1]]for q,o in zip(F,start)for j in range(1,len(q)-1)])
  sk=[]
  for si in kids(i,'Deformer','Skin'):
   for c in kids(si.props[0],'Deformer','Cluster'):
    ix=c.value('Indexes');w=c.value('Weights')
    if ix is None or w is None:continue
    sk.append((text(c.props[1]),ix,w))
  sparse={}
  for b in kids(i,'Deformer','BlendShape'):
   for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
    for shape in kids(c.props[0],'Geometry','Shape'):
     ix=shape.value('Indexes')
     if ix is not None:sparse[text(c.props[1])]={'indices':ix,'fullWeights':c.value('FullWeights')}
  # Shape Vertex fields intentionally not accessed. Full original source binary retained untouched.
  result[name]={'P':P,'F':F,'T':T,'TU':TU,'TN':N,'skin':sk,'sparse':sparse}
 return result
def digest(q):
 return {'P':canonical(q['P']),'I':canonical(q['T']),'UV':canonical(q['TU']),'N':canonical(q['TN'])if q['TN']is not None else None,'nativeSkinClusters':[{ 'name':k,'indexSHA':canonical(i),'weightSHA':canonical(w)}for k,i,w in q['skin']]}
def support(q,key):
 ix=np.asarray(q['sparse'][key]['indices'],int);a=np.zeros(len(q['P']),bool);a[ix]=True
 cc0=components(q['P'],q['F'],weld=False);cc1=components(q['P'],q['F'],weld=True)
 rowsets=lambda cc:sorted(tuple(sorted(map(int,c['rawVIndices'])))for c in cc)
 same=rowsets(cc0)==rowsets(cc1)
 roster=[]
 for k,c in enumerate(cc0):
  ids=np.asarray(c['rawVIndices']);n=int(a[ids].sum())
  if n:roster.append({'id':k,'sourceSparseRows':n,'componentV':len(ids),'T':int(c['tri'])})
 whole=bool(roster and all(r['sourceSparseRows']==r['componentV']for r in roster)and same)
 f_any=a[q['T']].any(1);f_all=a[q['T']].all(1);whole &= bool(np.array_equal(f_any,f_all))
 return a,f_all,{'eligibleCompleteComponent':bool(whole),'rawIndexedComponents':len(cc0),'positionWeldComponents1e7m':len(cc1),'sameComponentVertexMembership':same,'components':roster,'nativeSparseRowCount':len(ix),'nativeSparseRowsSHA':sha(np.asarray(ix,dtype='<i8').tobytes()),'allCornerT':int(f_all.sum()),'anyCornerT':int(f_any.sum()),'actualAuthorFullWeights':np.asarray(q['sparse'][key]['fullWeights']).tolist()}
def local_camera(q,a):
 p=q['P'][a];center=(p.min(0)+p.max(0))/2
 span=max(.14,float(np.ptp(p,axis=0).max())*4)
 return {'center':center.tolist(),'span':span,'nativeNeutralBounds':np.vstack((p.min(0),p.max(0))).tolist()}
def render(g,tex,clothesP,draw_clothes,y,center,span,n=N):
 b=g['Body'];c=g['clothes'];P=np.vstack((b['P'],clothesP));allF=np.vstack((b['T'],c['T']+len(b['P'])));U=np.concatenate((b['TU'],c['TU']))
 ids=np.r_[np.arange(len(b['T'])),np.flatnonzero(draw_clothes)+len(b['T'])]
 cam=Camera(center,span,y,0,(n,n));h,bc,dep=raster(cam(P),allF[ids],cam.size,one_sided=False);ok=h>=0;trueid=np.full(h.shape,-1,int);trueid[ok]=ids[h[ok]];im=np.full((n,n,3),240,np.uint8);uv=np.einsum('ni,nij->nj',bc[ok],U[trueid[ok]]);xx=np.clip(np.floor(uv[:,0]*tex.shape[1]).astype(int),0,tex.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*tex.shape[0]).astype(int),0,tex.shape[0]-1);im[ok]=tex[yy,xx,:3]
 return im,trueid
def texture(tex):
 a=np.asarray(Image.open(BytesIO(tex)).convert('RGBA'));assert np.all(a[:,:,3]==255);return a[:,:,:3]
if __name__=='__main__':
 raw,tx=source_bytes();g=load_neutral(raw);q=g['clothes'];tex=texture(tx);rows={}
 for k in KEYS:
  a,f,rec=support(q,k);cam=local_camera(q,a);vis=[]
  own=np.r_[np.zeros(len(g['Body']['T']),bool),f]
  # Known neutral only, development roster disjoint from held angles (0 not target source state).
  for y in (-45,45,-100,100):
   im,h=render(g,tex,q['P'],np.ones(len(q['T']),bool),y,cam['center'],cam['span'])
   vis.append({'yaw':y,'sourceNeutralActualVisibleSupportPixels':int(((h>=0)&own[np.maximum(h,0)]).sum())})
  rec['fixedLocalCamera']=cam;rec['knownNeutralDevVisibility']=vis;rec['knownNeutralVisibleQualification']=sum(x['sourceNeutralActualVisibleSupportPixels']>=25 for x in vis)>=2
  rows[k]=rec
 abstain={}
 for part,key in (('Body','Shoulder_OFF'),('Body','Nail_Off'),('clothes','Shoulder_OFF'),('clothes','Nail_Off')):
  _,_,u=support(g[part],key);abstain[part+'/'+key]=u;assert not u['eligibleCompleteComponent']
 result={'actualOriginalFBXSHA':sha(raw),'actualSourceTextureSHA':sha(tx),'actualNeutralAttributeIdentity':{k:digest(q)for k,q in g.items()},'targetNativeSparseMetadataQualification':rows,'partialNativeOFFExplicitAbstention':abstain,'scope':'Source-neutral data and sparse author row IDs only; no selected authored displacement or target OFF raster accessed. Full original binary retains all rig/morph/geometry.'}
 wr(D/'neutral-support-qualification.json',result);print('qualificationSHA',hashfile(D/'neutral-support-qualification.json'))
 for k,r in rows.items():print(k,r)
