from pathlib import Path
import sys,io,json,hashlib,numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R=Path('/home/ubuntu/animaker-migration62/consolidated-role-worktree')
sys.path.insert(0,str(R/'researches/Q4/e5/code'))
from glb_io import read,acc
P=R/'dist/pilot/anime-pilot.glb';j,b=read(P);n=next(q for q in j['nodes']if q.get('name')=='Hair');pr=j['meshes'][n['mesh']]['primitives'][0]
A={k:acc(j,b,v)for k,v in pr['attributes'].items()};F=acc(j,b,pr['indices']).reshape(-1,3);N=len(A['POSITION'])
q=F.astype(int);e=np.stack([q,np.roll(q,-1,1)],-1).reshape(-1,2);nc,lab=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(N,N)).tocsr(),directed=False)
assert all(np.all(lab[f]==lab[f[0]])for f in F)
m=j['materials'][pr['material']];t=j['textures'][m['pbrMetallicRoughness']['baseColorTexture']['index']];i=j['images'][t['source']];v=j['bufferViews'][i['bufferView']];raw=b[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']];im=Image.open(io.BytesIO(raw));pix=np.asarray(im)
print('source',hashlib.sha256(P.read_bytes()).hexdigest(),'mesh',N,len(F),'components',nc,'material',m,'sampler',j['samplers'][t['sampler']],'image',im.size,im.mode,'SHA',hashlib.sha256(raw).hexdigest(),'skin',n.get('skin'),'morphs',len(pr.get('targets',[])))
stats=[]; e=F
for k in range(nc):
 ids=np.flatnonzero(lab==k);tri=F[lab[F[:,0]]==k];p=A['POSITION'][tri].astype(float);uv=A['TEXCOORD_1'][ids];u=A['TEXCOORD_1'][tri].astype(float)
 ar=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)/2
 col,cnt=np.unique(A['__DRAWING'][ids,0],return_counts=True);tags=np.unique(np.floor(A['TEXCOORD_0'][ids,0]/10).astype(int)%10)
 cross=(u[:,1,0]-u[:,0,0])*(u[:,2,1]-u[:,0,1])-(u[:,1,1]-u[:,0,1])*(u[:,2,0]-u[:,0,0]);nuv=len(np.unique(uv,axis=0))
 d={'component':int(k),'V':len(ids),'T':len(tri),'col':len(col),'rows':int(cnt[0]),'rectangular':bool(np.all(cnt==cnt[0])),'tags':tags.tolist(),'uniqueUV':nuv,'uv_bounds_px':(np.vstack([uv.min(0),uv.max(0)])*im.size[0]).round(2).tolist(),'area_m2':float(ar.sum()),'uvAreaPx2':float(np.abs(cross).sum())*.5*im.size[0]**2}
 stats.append(d)
 print(d)
res={'source_glb_SHA256':hashlib.sha256(P.read_bytes()).hexdigest(),'texture_sha':hashlib.sha256(raw).hexdigest(),'texture_size':list(im.size),'vertexCount':N,'triangleCount':len(F),'component_count':nc,'UV0_and_UV1_present':True,'material':m,'skin':n.get('skin'),'morphs':len(pr.get('targets',[])),'islands':stats}
Path('hair-inventory.json').write_text(json.dumps(res,indent=2)+'\n')
