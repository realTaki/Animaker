"""One common native actual anatomical motion and two four-slot source weight exports."""
import copy,struct,json,time,sys
import numpy as np
from mapped_motion import *
from posed_glb import PosedGLB
class Appender:
 def __init__(self,g):self.doc=copy.deepcopy(g.doc);self.bin=bytearray(g.file.bin)
 def add(self,x,kind,component,bounds=False):
  data=np.ascontiguousarray(x,'<f4'if component==5126 else '<u2')
  while len(self.bin)%4:self.bin.append(0)
  j=len(self.doc['bufferViews']);self.doc['bufferViews'].append({'buffer':0,'byteOffset':len(self.bin),'byteLength':data.nbytes});self.bin.extend(data.tobytes());a={'bufferView':j,'componentType':component,'count':len(data),'type':kind}
  if bounds:a.update(min=data.reshape(len(data),-1).min(0).tolist(),max=data.reshape(len(data),-1).max(0).tolist())
  i=len(self.doc['accessors']);self.doc['accessors'].append(a);return i
 def write(self,p):
  j=self.doc;j['buffers'][0]['byteLength']=len(self.bin);b=json.dumps(j,separators=(',',':')).encode();b+=b' '*((-len(b))%4);self.bin.extend(b'\0'*((-len(self.bin))%4));p.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(b)+8+len(self.bin))+struct.pack('<II',len(b),0x4e4f534a)+b+struct.pack('<II',len(self.bin),0x004e4942)+self.bin)
def matrix(g,clip,t):
 W=g.world(moved=g._at_time(clip,float(t)))if clip else g.world();skin=g.doc['skins'][0];ib=g.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);return np.array([W[j]for j in skin['joints']])@ib
def native_label(c):return 'Mapped_Pilot_'+c
def roster(src):
 return {c:[{'index':int(np.floor((len(src.s.clip_keys(c))-1)*f)),'key':float(src.s.clip_keys(c)[int(np.floor((len(src.s.clip_keys(c))-1)*f))]),'mid':float(np.mean(src.s.clip_keys(c)[int(np.floor((len(src.s.clip_keys(c))-1)*f)):int(np.floor((len(src.s.clip_keys(c))-1)*f))+2]))}for f in (.20,.40,.60,.80)]for c in CLIPS}
def exact_common(src,tgt,mode):
 old=src.doc;new=tgt.doc;assert bytes(tgt.file.bin[:len(src.file.bin)])==bytes(src.file.bin)
 for k in old:
  if k not in ('buffers','bufferViews','accessors','animations'if mode=='T'else 'meshes'):assert old[k]==new[k],k
 for k in ('bufferViews','accessors'):assert new[k][:len(old[k])]==old[k]
 if mode=='T':assert new['animations'][:len(old['animations'])]==old['animations']
def main():
 start=time.monotonic();s=Source();a=Appender(s.g);need=set()
 for n,i,p,J,W in s.actual_owners():
  affected=(W>0).sum(1)>4;need.update(int(j)for j in J[affected][W[affected]>0])
 need=sorted(need)
 for c in CLIPS:
  ts=s.s.clip_keys(c);tr={};ti=a.add(ts,'SCALAR',5126,True)
  for t in ts:
   m=s.drive(c,float(t))
   for (i,k),v in m.items():assert k=='rotation';tr.setdefault(i,[]).append(v)
  anim={'name':native_label(c),'samplers':[],'channels':[]}
  for i,Q in sorted(tr.items()):
   assert len(Q)==len(ts)
   # Native shortest-sign continuity; same rotation orientation as independently mapped input.
   Q=np.array(Q)
   for k in range(1,len(Q)):
    if Q[k-1]@Q[k]<0:Q[k]*=-1
   qi=a.add(Q,'VEC4',5126);idx=len(anim['samplers']);anim['samplers'].append({'input':ti,'output':qi,'interpolation':'LINEAR'});anim['channels'].append({'sampler':idx,'target':{'node':i,'path':'rotation'}})
  a.doc['animations'].append(anim)
 P=D/'private-T-full8.glb';a.write(P);t=PosedGLB(P);exact_common(s.g,t,'T')
 # Source known actual native matrices check before either candidate:
 qual={};allmax=0.;mappingmax=0.
 for c in [native_label(x)for x in CLIPS]+[x['name']for x in s.g.doc['animations']]:
  ts=t.clip_keys(c);tm=(ts[:-1]+ts[1:])*.5;V=[];A=[]
  for z in np.r_[ts,tm]:
   if time.monotonic()-start>300:raise SystemExit('STOP pre-candidate common matrix qualification time cap')
   M=matrix(t,c,float(z));diff=float(max(abs(M[j]-M[s.groups[j]]).max()for j in need));V.append(diff)
   if c.startswith('Mapped_Pilot_'):
    ref=s.mat(c.removeprefix('Mapped_Pilot_'),float(z));A.append(float(abs(M-ref).max()))
  qual[c]={'key_count':len(ts),'midpoint_count':len(tm),'max_actual_native_helper_matrix_difference':max(V),'max_native_vs_independent_mapped_matrix_difference':max(A)if A else None}
  allmax=max(allmax,max(V));mappingmax=max(mappingmax,max(A)if A else 0.)
 r={'source_original_sha256':SOURCE,'common_T_sha256':SHA(P),'actual_common_source_original_geometry_and_clips_exact':True,'source_candidate_native_actual_motion_qualification':qual,'max_native_helper_matrix_difference':allmax,'max_native_vs_analytic_mapped_matrix_diff':mappingmax,'all_positive_support_joints':len(need),'actual_support_condition_pass':allmax<=1e-6,'independent_native_actual_mapping_readback_s':time.monotonic()-start,'fixed_held':roster(s)}
 (D/'common-T-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
 if allmax>1e-6:raise SystemExit('STOP common native helper matrix equivalence')
 if not np.isfinite(mappingmax)or mappingmax>1e-5:raise SystemExit('STOP common native mapping decode')
 both={}
 for arm in ('A','B'):
  a=Appender(t);rec={}
  for n,i,p,J,W in s.actual_owners():
   if W.shape[1]<=4:continue
   at=p['attributes'];j0=s.g.array(at['JOINTS_0']).copy();w0=s.g.array(at['WEIGHTS_0']).copy();mask=(W>0).sum(1)>4;assert not np.any(W[~mask,4:]>0)
   for row in np.flatnonzero(mask):
    ids=J[row][W[row]>0];ws=W[row][W[row]>0]
    if arm=='A':
     idx=np.lexsort((ids,-ws))[:4];jj=ids[idx];ww=ws[idx]/ws[idx].sum()
    else:
     group=s.groups[ids];uq=np.unique(group);assert len(uq)<=4
     v=np.array([ws[group==j].sum()for j in uq]);order=np.lexsort((uq,-v));jj=uq[order];ww=v[order]/v.sum()
    j0[row]=0;w0[row]=0.;j0[row,:len(jj)]=jj;w0[row,:len(jj)]=ww
   assert np.isfinite(w0).all()and (w0>=0).all()and np.max(abs(w0.sum(1)-1))<1e-6
   mesh=a.doc['meshes'][s.g.nodes[i]['mesh']];q=mesh['primitives'][0];aa=q['attributes'];aa['JOINTS_0']=a.add(j0,'VEC4',5123);aa['WEIGHTS_0']=a.add(w0,'VEC4',5126);aa.pop('JOINTS_1');aa.pop('WEIGHTS_1')
   rec[n]={'actual_affected_raw_rows':int(mask.sum()),'exact_unaffected_raw_JW':True,'new_max_positive':int((w0>0).sum(1).max()),'new_normalized_weight_max_error':float(abs(w0.sum(1)-1).max()),'effective_four_slots':True}
  path=D/f'private-{arm}.glb';a.write(path);z=PosedGLB(path);exact_common(t,z,arm)
  for i,k,n,p in t.surfaces():
   new=next(x for j,l,m,x in z.surfaces()if m==n);old=p['attributes'];Q=new['attributes']
   if n in rec:
    assert {k:v for k,v in old.items()if not k.startswith(('JOINTS_','WEIGHTS_'))}=={k:v for k,v in Q.items()if not k.startswith(('JOINTS_','WEIGHTS_'))};assert sorted(k for k in Q if k.startswith('JOINTS_'))==['JOINTS_0'];assert sorted(k for k in Q if k.startswith('WEIGHTS_'))==['WEIGHTS_0']
    W=np.hstack([t.array(old['WEIGHTS_0']),t.array(old['WEIGHTS_1'])]);mask=(W>0).sum(1)>4;assert np.array_equal(t.array(old['JOINTS_0'])[~mask],z.array(Q['JOINTS_0'])[~mask]);assert np.array_equal(t.array(old['WEIGHTS_0'])[~mask],z.array(Q['WEIGHTS_0'])[~mask])
   else:assert p==new
  both[arm]={'sha256':SHA(path),'bytes':path.stat().st_size,'native_integrity':True,'actual_owners':rec}
 E={'original_source_sha256':SOURCE,'common_T':r,'native_common_source_bytes':P.stat().st_size,'candidate_arms':both,'actual_total_seconds':time.monotonic()-start}
 (D/'export-receipt.json').write_text(json.dumps(E,indent=2)+'\n');print(json.dumps(E,indent=2),flush=True)
if __name__=='__main__':main()
