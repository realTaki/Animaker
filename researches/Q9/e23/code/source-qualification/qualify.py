from pathlib import Path
import os
import sys,json,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
p=Path(os.environ['ANIMAKE_AKANE_VRM']).resolve();assert hashlib.sha256(p.read_bytes()).hexdigest()=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409';m=PosedGLB(p);parts={a.name:a for a in m.parts()}
for node,j,name,r in m.surfaces():
 if r['material']!=1:continue
 a=r['attributes'];F0=m.triangles(name,r);used,iv=np.unique(F0,return_inverse=True);F=iv.reshape(-1,3);P=m.array(a['POSITION'])[used];Q=parts[name].points[used];U=m.array(a['TEXCOORD_0'])[used];N=m.array(a['NORMAL'])[used];J=m.array(a['JOINTS_0'])[used].astype(int);W=m.array(a['WEIGHTS_0'])[used];names=[m.nodes[s].get('name')for s in m.doc['skins'][m.nodes[node]['skin']]['joints']];M=np.stack([m.array(i['POSITION'])[used]if'POSITION'in i else np.zeros_like(P)for i in r['targets']]);MN=np.stack([m.array(i['NORMAL'])[used]if'NORMAL'in i else np.zeros_like(P)for i in r['targets']]);print('hair raw',len(F),len(P),'J unique',len(np.unique(J[W>.001])),'active morph positions',sum(np.any(abs(M)>1e-8,axis=(1,2))),'raw/rest max mm',abs(P-Q).max()*1000)
 v,ii,rev=np.unique(P,axis=0,return_index=True,return_inverse=True);g=rev[F];es=np.vstack([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]);n,l=connected_components(coo_matrix((np.ones(len(es)),tuple(es.T)),shape=(len(v),len(v))).tocsr(),directed=False);sz=np.bincount(l[g[:,0]]);o=sorted(range(n),key=lambda i:(-sz[i],float(v[l==i,0].mean())));L=np.zeros(n,int);L[o]=np.arange(1,n+1);cl=L[l[g[:,0]]];raw_label=L[l[rev]]
 def topo(f,p):
  es=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);E,ct=np.unique(np.sort(es,axis=1),axis=0,return_counts=True);A=np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1);return {'V':len(np.unique(f)),'T':len(f),'boundary':int((ct==1).sum()),'nonmanifold':int((ct>2).sum()),'degenerate':int((A<=1e-12).sum()),'Euler':len(np.unique(f))-len(E)+len(f)}
 multiplicity=np.bincount(rev);seam=multiplicity[rev]>1;solid=np.isfinite(W).all(1)&(W.sum(1)>0)
 # Raw boundary vertices and duplicate physical seam always protected.
 ed,ec=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0,return_counts=True);bd=np.zeros(len(P),bool);bd[ed[ec!=2].ravel()]=True;lock=seam|bd
 area=np.linalg.norm(np.cross(Q[F[:,1]]-Q[F[:,0]],Q[F[:,2]]-Q[F[:,0]]),axis=1);degen=area<1e-12;lock[F[degen].ravel()]=True
 # Actual all native skin influence vectors without normalization change.
 weights=np.zeros((len(P),len(names)));np.add.at(weights,(np.arange(len(P))[:,None],J),W)
 elig=(~lock[ed[:,0]])&(~lock[ed[:,1]])&(ec==2)&(np.linalg.norm((Q[ed[:,0]]-Q[ed[:,1]])*1000,axis=1)<=30)&(np.abs(weights[ed[:,0]]-weights[ed[:,1]]).sum(1)<=.20)&(np.linalg.norm(M[:,ed[:,0]]-M[:,ed[:,1]],axis=-1).max(0)<=.025)
 rows=[]
 for i in range(1,n+1):
  ff=F[cl==i];wf=g[cl==i];u=np.unique(ff);ee=raw_label[ed[:,0]]==i;tot=topo(ff,Q);wop=topo(wf,v);r0={'id':i,'T':len(ff),'raw_topology':tot,'welded_topology':wop,'locked':int(lock[u].sum()),'eligible_initial_edges':int((ee&elig).sum()),'active_joints':len(np.unique(J[u][W[u]>.02])),'active_morph_vertices':int(np.any(abs(M[:,u])>1e-8,axis=(0,2)).sum()),'max_span_mm':float(np.ptp(Q[u],axis=0).max()*1000)};rows.append(r0);print(i,len(ff),len(u),wop['boundary'],wop['nonmanifold'],wop['degenerate'],'lock',r0['locked'],'eligible',r0['eligible_initial_edges'],'joints',r0['active_joints'],'morphV',r0['active_morph_vertices'])
 print('global',len(P),len(F),'locked',lock.sum(),'initial edges',elig.sum(),topo(F,Q),topo(g,v))
 print('SPRINGS',[(len(x.get('bones',[])),x.get('comment'),[m.nodes[y].get('name')for y in x.get('bones',[])][:5])for x in m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups']])
 np.savez_compressed('private-native-hair.npz',P=Q,F=F,original_P=P,source_raw_index=used,U=U,N=N,J=J,W=W,denseW=weights,morphP=M,morphN=MN,physical_label=cl,raw_label=raw_label,raw_lock=lock,initial_eligible=elig,edge=ed,joint_names=names)
 (Path('qualification.json')).write_text(json.dumps({'source_sha256':'68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409','source_scope':'Actual native CC0 Akane 1.0 VRM, whole material1; native UV raw seams, native skin/morph actual. No fit/decimation.','source_raw_vertices':len(P),'source_T':len(F),'physical_masses':n,'source_morph_targets':len(M),'native_springs':len(m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups']),'native_animations':len(m.doc.get('animations',[])),'raw_locked_vertices':int(lock.sum()),'initial_eligible_edges':int(elig.sum()),'qual':rows},indent=2))
