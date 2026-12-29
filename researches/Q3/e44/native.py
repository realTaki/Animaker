"""Actual native known-mesh chart extraction with exact raw source scope; no candidate generator."""
import hashlib,json,numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from posed_glb import PosedGLB
SOURCES={'Pee-AvatarSample-A':{'sha':'8fa54b3a91843e6d6085021acbd65ce0c2dd4b73598ed24af12357b436faf2fc','materials':(11,12,13,14),'target':8,'rows':33,'T':194,'scope_material':13,'scope_name':'Hair/2','rails':3},'Miry-imagine-anime':{'sha':'efdfc7e11e26dbfb5ca21c6d2ffef9037a120b0f463b21b3f9cd7b7411579b23','materials':(16,),'target':22,'rows':52,'T':308,'scope_material':16,'scope_name':'Hair/0','rails':3}}
VIEWS=((22,15),(67,-10),(112,20),(157,-15),(202,10),(247,-20),(292,15),(337,-10))
NATIVE_CONTROL_N=1

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def rot(a,deg):
 c,s=np.cos(np.radians(deg)),np.sin(np.radians(deg))
 if a=='X':return np.array([[1,0,0],[0,c,-s],[0,s,c]])
 if a=='Y':return np.array([[c,0,s],[0,1,0],[-s,0,c]])
 assert a=='Z';return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def native_poses(m):
 roots=set(j for g in m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups']if str(g.get('comment','')).lower()=='hair'for j in g['bones']);assert roots
 def ancestor(k):
  while k in m.parent:
   k=m.parent[k]
   if k in roots:return True
  return False
 rs=sorted(j for j in roots if not ancestor(j));names=[m.nodes[j]['name']for j in rs];assert len(names)==len(set(names))
 s=[1 if i%2==0 else -1 for i in range(len(rs))]
 return rs,names,{'rest':{},'H1':{n:rot('X',11*a)for n,a in zip(names,s)},'H2':{n:rot('Z',-14*a)for n,a in zip(names,s)},'H3':{n:rot('Y',9*a)@rot('X',-8*a)for n,a in zip(names,s)}}
def geometry(name,src):
 spec=SOURCES[name];assert sha(src)==spec['sha'];m=PosedGLB(src);parts={p.name:p for p in m.parts()};P=[];Q=[];U=[];F=[];records=[];off=0;faceoff=0
 for n,k,pname,p in m.surfaces():
  if p.get('material')not in spec['materials']:continue
  a=p['attributes'];f=m.triangles(pname,p);used,iv=np.unique(f,return_inverse=True);p0=m.array(a['POSITION'])[used];q=parts[pname].points[used];uv=m.array(a['TEXCOORD_0'])[used]
  records.append({'n':n,'name':pname,'p':p,'used':used,'off':off,'end':off+len(used),'foff':faceoff,'fend':faceoff+len(f)})
  P.append(p0);Q.append(q);U.append(uv);F.append(iv.reshape(-1,3)+off);off+=len(used);faceoff+=len(f)
 P,Q,U,F=np.vstack(P),np.vstack(Q),np.vstack(U),np.vstack(F)
 V,ii,iv=np.unique(P,axis=0,return_index=True,return_inverse=True);Vw=Q[ii];dup_rest=float(np.max(abs(Q-Vw[iv])));assert dup_rest<=1e-8
 G=iv[F];e=np.vstack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);nc,l=connected_components(coo_matrix((np.ones(len(e),'u1'),tuple(e.T)),shape=(len(V),len(V))).tocsr(),directed=False);assert np.all(l[G]==l[G[:,0],None]);sz=np.bincount(l[G[:,0]]);order=sorted(range(nc),key=lambda k:(-int(sz[k]),float(V[l==k,0].mean()),k));cl=np.empty(nc,int);cl[order]=np.arange(1,nc+1);owners=cl[l];fo=owners[G[:,0]]
 target=spec['target'];tf=np.where(fo==target)[0];f=G[tf];u=np.unique(f);ix=np.where(owners[iv]==target)[0];assert len(f)==spec['T'] and len(u)==spec['rows']*spec['rails']
 uu=np.round(U[ix,0],5);vv=np.round(U[ix,1],5);ul,vl=np.unique(uu),np.unique(vv);assert len(ul)==spec['rails']+1 and len(vl)==spec['rows'];rr=[]
 for y in vl:
  r=[]
  for x in ul:
   p=np.unique(iv[ix[(vv==y)&(uu==x)]]);assert len(p)==1;r.append(p[0])
  rr.append(r)
 R=np.array(rr,int);assert np.all(R[:,0]==R[:,-1]);R=R[:,:-1];assert len(np.unique(R))==R.size and set(R.ravel())==set(u)
 # Same actual chart direction gauge as scout (higher native rest Y end first, no root identity assumption). Station arc raw measured original input.
 if Vw[R[0]].mean(0)[1]<Vw[R[-1]].mean(0)[1]:R=R[::-1]
 ed=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);E,eid,ct=np.unique(np.sort(ed,axis=1),axis=0,return_inverse=True,return_counts=True);sg=np.bincount(eid,weights=np.where(ed[:,0]<ed[:,1],1,-1));area=np.linalg.norm(np.cross(V[f[:,1]]-V[f[:,0]],V[f[:,2]]-V[f[:,0]]),axis=1)
 topo={'closed':bool(np.all(ct==2)),'oriented':bool(np.all(sg==0)),'Euler':len(u)-len(E)+len(f),'minimum_cross_area_m2':float(area.min()),'degenerate_T_le1e16m2':int((area<=1e-16).sum())};edges=set(map(tuple,E));assert all(tuple(sorted((a,b)))in edges for k in range(spec['rails'])for a,b in zip(R[:-1,k],R[1:,k])) and all(tuple(sorted((r[k],r[(k+1)%spec['rails']])))in edges for r in R for k in range(spec['rails']));assert topo['closed'] and topo['Euler']==2 and topo['oriented'] and topo['degenerate_T_le1e16m2']==0
 # Unique existing native primitive and exact source raw slots covering only selected faces.
 recs=[r for r in records if np.any((ix>=r['off'])&(ix<r['end']))];assert len(recs)==1;r=recs[0];assert r['name']==spec['scope_name'] and r['p']['material']==spec['scope_material'];assert np.all((tf>=r['foff'])&(tf<r['fend']));p=r['p'];A=p['attributes'];pa=A['POSITION'];rawids=r['used'][ix-r['off']];groups=iv[ix];faceids=tf-r['foff'];rawF=m.triangles(r['name'],p);assert set(np.unique(rawF[faceids]))==set(rawids)
 assert not set(rawids)&set(np.unique(np.delete(rawF,faceids,axis=0)))
 for n,k,nm,pr in m.surfaces():
  if nm!=r['name'] and pr['attributes']['POSITION']==pa:assert not set(rawids)&set(np.unique(m.triangles(nm,pr)))
 assert not p.get('targets') and not any(m.nodes[r['n']].get('weights',[]));assert len(m.doc.get('animations',[]))==0
 ap=m.doc['accessors'][pa];bv=m.doc['bufferViews'][ap['bufferView']];stride=bv.get('byteStride',12);assert ap['componentType']==5126 and ap['type']=='VEC3' and not ap.get('sparse')and not ap.get('normalized') and bv.get('buffer',0)==0 and stride>=12 and ap.get('byteOffset',0)+(ap['count']-1)*stride+12<=bv['byteLength'];assert ap['bufferView'] not in [m.doc['accessors'][x]['bufferView']for x in A.values()if x!=pa] or stride>12
 # Exact native row lookup for each raw slot, all duplicates share selected physical ring/rail coords and actual normalized W.
 map0={int(x):(j,k)for j,row in enumerate(R)for k,x in enumerate(row)};coords=np.asarray([map0[int(g)]for g in groups],int);assert np.array_equal(m.array(pa)[rawids],V[R][coords[:,0],coords[:,1]])
 skin=m.doc['skins'][m.nodes[r['n']]['skin']];js=m.array(A['JOINTS_0'])[rawids].astype(int);ww=m.array(A['WEIGHTS_0'])[rawids].astype(float);assert (ww>=0).all()and np.isfinite(ww).all()and (ww.sum(1)>0).all();ww/=ww.sum(1,keepdims=True);dw=np.zeros((len(rawids),len(skin['joints'])));np.add.at(dw,(np.arange(len(rawids))[:,None],js),ww);first={};du=0.
 for g,w in zip(groups,dw):
  if g in first:du=max(du,float(np.max(abs(first[g]-w))))
  else:first[g]=w
 assert du<=1e-8
 P4=V[R];C=P4.mean(1);L=np.linalg.norm(np.diff(C,axis=0),axis=1);arc=np.r_[0,np.cumsum(L)];t=arc/arc[-1];assert (np.diff(t)>1e-10).all();vec=np.diff(C,axis=0)/L[:,None];ang=np.degrees(np.arccos(np.clip(np.sum(vec[1:]*vec[:-1],axis=1),-1,1)));k=max(1,int(np.ceil(len(ang)*.2)));turn=float(ang.sum());conc=float(np.sort(ang)[-k:].sum()/max(turn,1e-20));half=float(np.linalg.norm(P4-C[:,None,:],axis=2).max()*1000.)
 return {'m':m,'records':records,'r':r,'P4':P4,'t':t,'R':R,'rawids':rawids,'rawcoords':coords,'groups':groups,'faceids':faceids,'V':V,'Vw':Vw,'G':G,'owners':owners,'fo':fo,'target':target,'native_geom_info':{'selected_hair_T':len(F),'selected_hair_physical_owners':nc,'topology':topo,'original_raw_target_slots':len(rawids),'original_target_T':len(f),'native_chart_rows':len(R),'native_rails':spec['rails'],'original_arc_length_mm':float(arc[-1]*1000),'centerline_total_turn_deg':turn,'top20pct_turn_fraction':conc,'peak_turn_deg':float(ang.max()),'max_halfsection_mm':half,'rest_duplicate_max_m':dup_rest,'target_duplicate_normalized_W_max':du,'target_active_joint_count':int((dw.max(0)>1e-7).sum()),'position_accessor':int(pa),'position_accessor_stride_bytes':stride,'source_full_T':sum(len(p.triangles)for p in parts.values()),'source_original_clips':0}}
