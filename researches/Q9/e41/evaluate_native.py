"""Exact actual source/Candidate original native posed geometry plus independent live normal math."""
import sys,json,time,base64,hashlib
import numpy as np
from common import *
sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
def states(role,q):
 if role=='Pilot':
  return [{'label':x['label'],'clip':x.get('clip'),'time':x.get('time',0.),'morphs':x.get('morphs',{})}for x in q['actual_author_direct_control_roster']]
 out=[{'label':'neutral','clip':None,'time':0.,'morphs':{}}]
 for x in q['actual_native_weight_clip_roster']:
  out.extend([{'label':x['native_clip']+' peak','clip':x['native_clip'],'time':x['held_peak_time'],'morphs':{}},{'label':x['native_clip']+' midpoint','clip':x['native_clip'],'time':x['held_adjacent_midpoint_time'],'morphs':{}}])
 return out
def normal_pose(g,clip,t,overrides):
 moved=g._at_time(clip,t)if clip else {};place=g.world(moved=moved);skinM={};rows={};zeros=0;finite=True
 for i,k,n,p in g.surfaces():
  at=p['attributes'];N=g.array(at['NORMAL']).copy();node=g.nodes[i];mesh=g.doc['meshes'][node['mesh']];names=g.morph_names(i);W=np.zeros(len(names));w=moved.get((i,'weights'),node.get('weights',mesh.get('weights',())));W[:len(w)]=w
  for j,key in enumerate(names):
   if key in overrides:W[j]=overrides[key]
  for a,targ in zip(W,p.get('targets',[])):
   if a and 'NORMAL'in targ:N+=a*g.array(targ['NORMAL'])
  if 'skin'in node:
   idx=node['skin']
   if idx not in skinM:
    s=g.doc['skins'][idx];M=np.array([place[j]for j in s['joints']])
    if 'inverseBindMatrices'in s:M=M@g.array(s['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
    skinM[idx]=M
   S=sum(k.startswith('JOINTS_')for k in at);J=np.hstack([g.array(at[f'JOINTS_{j}'])for j in range(S)]).astype(int);Wt=np.hstack([g.array(at[f'WEIGHTS_{j}'])for j in range(S)]);Wt=Wt/Wt.sum(1,keepdims=True);M=np.einsum('vj,vjab->vab',Wt,skinM[idx][J]);N=np.einsum('vab,vb->va',M[:,:3,:3],N)
  else:N=N@np.linalg.inv(place[i][:3,:3])
  norm=np.linalg.norm(N,axis=1);zero=norm<1e-15;zeros+=int(zero.sum());finite&=bool(np.isfinite(N).all());rows[n]=(N,N/np.maximum(norm[:,None],1e-30))
 assert finite
 return rows,zeros
enc=lambda a:base64.b64encode(np.ascontiguousarray(a,'<f4').tobytes()).decode()
def main():
 rs=json.loads((D/'actual-source-expression-roster.json').read_text());result={};stockcfg={}
 for role,p in S.items():
  start=time.monotonic();A=PosedGLB(p);B=PosedGLB(D/f'private-{role}-B.glb');R=states(role,rs[role]);rows=[];stock=[];meta={};Araw,Abin=read(p)
  for i,k,n,q in A.surfaces():
   mid=A.nodes[i]['mesh'];P=A.array(q['attributes']['POSITION']);target=q.get('targets',[]);ids=np.arange(len(P))if target else np.unique([0,len(P)-1]);expected=[]
   for j,t in enumerate(target):
    for key,idx in t.items():expected.append({'target':j,'attribute':key.lower(),'source_raw_sha256':sha_bytes(raw_accessor(Araw,Abin,idx).tobytes())})
   meta[n]={'mesh':mid,'actual_vertices':len(P),'actual_triangles':len(A.triangles(n,q)),'source_native_morph_names':A.morph_names(i),'stock_read_ids':ids.tolist(),'actual_target_expected_raw_hashes':expected}
  for k,s in enumerate(R):
   if time.monotonic()-start>600:raise SystemExit('STOP actual source CPU evaluation cap')
   pa={x.name:x for x in A.parts(clip=s['clip'],time=s['time'],morphs=s['morphs'])};pb={x.name:x for x in B.parts(clip=s['clip'],time=s['time'],morphs=s['morphs'])};assert list(pa)==list(pb);na,za=normal_pose(A,s['clip'],s['time'],s['morphs']);nb,zb=normal_pose(B,s['clip'],s['time'],s['morphs']);maxp=0.;maxn=0.;samep=True;samen=True;origrows=0;out={}
   for n,x in pa.items():
    y=pb[n];p0,p1=na[n];q0,q1=nb[n];assert np.array_equal(x.triangles,y.triangles);samep&=np.array_equal(x.points,y.points);samen&=np.array_equal(p0,q0)and np.array_equal(p1,q1);maxp=max(maxp,float(np.linalg.norm(x.points-y.points,axis=1).max())*1000);maxn=max(maxn,float(np.max(abs(p1-q1))));origrows+=len(x.points);out[n]=enc(x.points[meta[n]['stock_read_ids']])
   row={**s,'actual_all_native_part_count':len(pa),'actual_all_posed_raw_rows':origrows,'all_actual_cpu_P_I_exact':bool(samep),'all_independent_native_skin_morph_N_exact':bool(samen),'cpu_pose_source_B_P_max_mm':maxp,'cpu_posed_N_max_abs_error':maxn,'source_actual_zero_direction_rows':za,'B_actual_zero_direction_rows':zb}
   rows.append(row);stock.append({'state':s,'expected_cpu_source_world_P':out});print(role,k,s['label'],'actual P/N',samep,samen,'rows',origrows,'sec',time.monotonic()-start,flush=True)
  out={'original_sha256':sha(p),'B_sha256':sha(D/f'private-{role}-B.glb'),'all_source_actual_meshes':len(meta),'held_native_state_count':len(rows),'all_pose_P_I_exact':all(r['all_actual_cpu_P_I_exact']for r in rows),'all_independent_pose_N_exact':all(r['all_independent_native_skin_morph_N_exact']for r in rows),'max_actual_pose_P_mm':max(r['cpu_pose_source_B_P_max_mm']for r in rows),'max_pose_N_error':max(r['cpu_posed_N_max_abs_error']for r in rows),'total_actual_posed_vertex_rows':sum(r['actual_all_posed_raw_rows']for r in rows),'all_source_original_native_clips':{a['name']:len(a['channels'])for a in A.doc.get('animations',[])},'elapsed_s':time.monotonic()-start,'actual_states':rows}
  result[role]=out;stockcfg[role]={'camera':{'center':rs[role]['source_author_neutral_actual_camera_center'],'span':rs[role]['source_author_neutral_actual_camera_span'],'yaws':rs[role]['fixed_camera_yaws']},'meshes':meta,'states':stock}
 (D/'actual-cpu-pose-normal-receipt.json').write_text(json.dumps(result,indent=2)+'\n');(D/'private-stock-cfg.json').write_text(json.dumps(stockcfg,separators=(',',':')))
 print(json.dumps({k:{x:y for x,y in v.items()if x!='actual_states'}for k,v in result.items()},indent=2))
if __name__=='__main__':main()
