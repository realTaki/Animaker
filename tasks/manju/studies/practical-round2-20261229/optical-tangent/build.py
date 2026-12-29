"""One actual fixed optical band refinement, using physical facet normal energy."""
import sys,json,hashlib,struct,copy
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_BRIDGE_WORK}/candidate.glb'))
O=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'))
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(P)=='3a8e2b87897bf43c6d244b3350a80b1d4a577b6d189fd252afffadd3dc901a7d'
assert sha(O)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'
mp=json.loads((D/'private-native-rings.json').read_text())
raw=P.read_bytes();ml,v,total=struct.unpack_from('<4sII',raw);assert (ml,v,total)==(b'glTF',2,len(raw))
jl,kind=struct.unpack_from('<II',raw,12);assert kind==0x4e4f534a;j=json.loads(raw[20:20+jl]);oldj=copy.deepcopy(j)
off=20+jl;bl,bk=struct.unpack_from('<II',raw,off);assert bk==0x004e4942 and off+8+bl==len(raw)
bin0=raw[off+8:];buf=bytearray(bin0);A=PosedGLB(P);old=PosedGLB(O);sur={n:(i,k,p)for i,k,n,p in A.surfaces()};os={n:p for i,k,n,p in old.surfaces()}
def append(a,old,is_pos):
 assert a.dtype==np.dtype('<f4')and a.ndim==2 and a.shape[1]==3
 while len(buf)%4:buf.append(0)
 offset=len(buf);payload=a.tobytes();buf.extend(payload)
 vi=len(j['bufferViews']);j['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(payload),'target':34962})
 ac=copy.deepcopy(j['accessors'][old]);ac['bufferView']=vi;ac['byteOffset']=0
 if is_pos:ac['min']=a.min(0).tolist();ac['max']=a.max(0).tolist()
 else:ac.pop('min',None);ac.pop('max',None)
 ai=len(j['accessors']);j['accessors'].append(ac);return ai
def facet(x,F):
 z=x[F];N=np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]);area=np.linalg.norm(N,axis=1)
 return N/np.maximum(area[:,None],1e-30),area,N
def vertex(x,F):
 N=facet(x,F)[2];out=np.zeros_like(x,dtype=float)
 for k in range(3):np.add.at(out,F[:,k],N)
 length=np.linalg.norm(out,axis=1);assert np.all(length>1e-15);return out/length[:,None]
def adj(F):
 e=np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1);faces=np.tile(np.arange(len(F)),3)
 order=np.lexsort((e[:,1],e[:,0]));es=e[order];ff=faces[order]
 u,idx,n=np.unique(es,axis=0,return_index=True,return_counts=True);g=n==2
 return u[g],np.stack((ff[idx[g]],ff[idx[g]+1]),axis=1)
data={}
for s in ('R','L'):
 name=f'eye.{s}/0';nn,k,p=sur[name];at=p['attributes'];oldat=os[name]['attributes']
 rawP=A.array(at['POSITION']);rawN=A.array(at['NORMAL']);oldP=old.array(oldat['POSITION']);F=A.triangles(name,p)
 rows={int(r):np.asarray(ids,int) for r,ids in mp[s]['eye_raw_rows'].items()};r5=rows[5]
 h=sur['head/0'][2]['attributes'];hs=mp[s]['skin_raw_ids'];assert np.array_equal(rawP[rows[6]],A.array(h['POSITION'])[hs])
 # all computations in mm for explicit parameter conditioning
 X=rawP.astype(float)*1000;u,v=np.asarray(mp[s]['axis_rows'],float);normal=np.cross(u,v);normal/=np.linalg.norm(normal)
 half=X[r5]-X[rows[4]];width=np.linalg.norm(np.stack((half@u,half@v),axis=1),axis=1);assert np.all(width>0)
 lim=np.minimum(1.5,.75*width)
 E,EF=adj(F);s4=np.all(np.isin(E,rows[4]),axis=1);s5=np.all(np.isin(E,r5),axis=1)
 sband=np.all(np.isin(E,np.r_[rows[4],r5,rows[6]]),axis=1)&~s4&~s5
 assert s4.sum()==s5.sum()==36 and sband.any()
 groups=[EF[s4],EF[s5],EF[sband]]
 def candidate(d):
  q=X.copy();q[r5]+=d[:,None]*normal;return q
 def residual(d):
  n=facet(candidate(d),F)[0]
  return np.r_[*[((n[g[:,0]]-n[g[:,1]])/np.sqrt(len(g))).ravel() for g in groups],np.sqrt(.025/len(d))*d/width]
 opt=least_squares(residual,np.zeros(len(r5)),bounds=(-lim,lim),method='trf',max_nfev=120,gtol=1e-10,ftol=1e-10,xtol=1e-10)
 assert opt.success and np.all(np.isfinite(opt.x))
 out=rawP.copy().astype('<f4');out[r5]=(candidate(opt.x)[r5]/1000).astype('<f4')
 fixed=np.setdiff1d(np.arange(len(out)),r5);assert np.array_equal(out[fixed],rawP[fixed])
 nrm=rawN.copy().astype('<f4');chg=np.r_[rows[4],r5,rows[6]];nrm[chg]=vertex(out.astype(float),F)[chg].astype('<f4')
 n,a,vec=facet(out.astype(float),F);n0,a0,vec0=facet(rawP.astype(float),F);no,ao,veco=facet(oldP.astype(float),F)
 def measures(N):
  return {key:np.percentile(np.degrees(np.arccos(np.clip(np.sum(N[g[:,0]]*N[g[:,1]],axis=1),-1,1))),[50,95,100]).tolist()for key,g in zip(('R4','R5','otherBand'),groups)}
 attrs=j['meshes'][j['nodes'][nn]['mesh']]['primitives'][k]['attributes'];assert attrs==at
 attrs['POSITION']=append(out,at['POSITION'],True);attrs['NORMAL']=append(nrm,at['NORMAL'],False)
 data[s]={'nfev':opt.nfev,'termination':opt.message,'initial_energy':float(np.sum(residual(np.zeros(len(r5)))**2)),'final_energy':float(np.sum(residual(opt.x)**2)),'max_normal_move_mm':float(np.abs(opt.x).max()),'bound_hits':int(np.isclose(np.abs(opt.x),lim,atol=1e-7).sum()),'min_max_halfwidth_mm':[float(width.min()),float(width.max())],'old_dihedral_p50_p95_max':measures(no),'closure_dihedral_p50_p95_max':measures(n0),'new_dihedral_p50_p95_max':measures(n),'modified_raw_P_rows':int(np.any(out!=rawP,axis=1).sum()),'all_non_R5_raw_P_exact':bool(np.array_equal(out[fixed],rawP[fixed])),'R5_chart_projection_max_move_mm':float(np.linalg.norm(np.column_stack(((out[r5]-rawP[r5])@u,(out[r5]-rawP[r5])@v)),axis=1).max()*1000),'min_facet_dot_vs_closure':float(np.sum(n*n0,axis=1).min()),'min_facet_dot_vs_old':float(np.sum(n*no,axis=1).min()),'min_area_ratio_vs_closure':float((a/a0).min()),'min_area_ratio_vs_old':float((a/ao).min()),'old_chart_sign_flips':int(((vec@normal)*(veco@normal)<=0).sum()),'min_area2_m2':float(a.min())}
j['buffers'][0]['byteLength']=len(buf);js=json.dumps(j,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4))
dest=D/'candidate.glb';dest.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(buf))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(buf),0x004e4942)+bytes(buf))
(D/'build-receipt.json').write_text(json.dumps({'closure_sha256':sha(P),'old_sha256':sha(O),'candidate_sha256':sha(dest),'closure_BIN_prefix_exact':bytes(buf[:len(bin0)])==bin0,'eyes':data},indent=2)+'\n')
print(json.dumps(data,indent=2))
