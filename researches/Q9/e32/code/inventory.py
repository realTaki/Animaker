"""Actual CC0 Akane costume native physical component source-only inventory."""
from pathlib import Path
import json,sys,hashlib,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
src=Path(__import__('os').environ['ANIMAKE_AKANE_VRM']);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(src)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409';m=PosedGLB(src);parts={p.name:p for p in m.parts()};rows=[]
for nd,j,name,r in m.surfaces():
 if r['material'] not in [3,4]:continue
 p=parts[name];f=p.triangles;u,iv=np.unique(f,return_inverse=True);g=iv.reshape(-1,3);a=r['attributes'];P=m.array(a['POSITION'])[u];Q=p.points[u];skin=m.doc['skins'][m.nodes[nd]['skin']];J=np.asarray(skin['joints'])[m.array(a['JOINTS_0'])[u].astype(int)];W=m.array(a['WEIGHTS_0'])[u];V,idx,rev=np.unique(P,axis=0,return_index=True,return_inverse=True);F=rev[g];Vw=Q[idx];E=np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1).reshape(-1,2);n,l=connected_components(coo_matrix((np.ones(len(E)),tuple(E.T)),shape=(len(V),len(V))).tocsr(),directed=False);sz=np.bincount(l[F[:,0]]);order=sorted(range(n),key=lambda k:(-sz[k],float(Vw[l==k,0].mean())));lab=np.empty(n,int);lab[order]=np.arange(1,n+1);owner=lab[l[F[:,0]]];car=[]
 for k in range(1,n+1):
  h=F[owner==k];x=Vw[np.unique(h)];ed,ct=np.unique(np.sort(np.stack([h[:,[0,1]],h[:,[1,2]],h[:,[2,0]]],axis=1).reshape(-1,2),axis=1),axis=0,return_counts=True);mask=lab[l[rev]]==k;jw=np.bincount(J[mask].ravel(),W[mask].ravel(),minlength=len(m.nodes));jids=jw.argsort()[::-1][:4];ww=[(m.nodes[z].get('name'),float(jw[z]/jw.sum()))for z in jids if jw[z]>0]
  row={'component':k,'T':len(h),'V':len(np.unique(h)),'boundary_edges':int((ct==1).sum()),'nonmanifold':int((ct>2).sum()),'Euler':len(np.unique(h))-len(ed)+len(h),'center_mm':(x.mean(0)*1000).round(1).tolist(),'span_mm':(np.ptp(x,axis=0)*1000).round(1).tolist(),'dominant_native_joint_weights':ww};car.append(row)
  if row['T']>=50:print(name,row)
 rows.append({'part':name,'material':r['material'],'components':car});np.savez_compressed(f'private-material{r["material"]}.npz',P=Vw,F=F,labels=owner,Q=Q,rawF=g,raw_to_physical=rev,raw_source_index=u,J=J,W=W)
Path('source-inventory.json').write_text(json.dumps(rows,indent=2))
