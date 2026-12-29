"""Read-only owner audit of actual matched allocation C against source PC and historical A.
No source/model exports, refitting, rerendering, or raw geometry in resulting receipt.
"""
from pathlib import Path
import sys,json,hashlib,time,numpy as np,statistics
R,O,A,H,OUT=map(Path,sys.argv[1:6]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact
t=time.monotonic()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.load(open(H/'result.json'));prev=json.load(open(O/'evaluation.json'));red=json.load(open(H/'reduction-receipt.json'))
assert sha(A/'C-12126.glb')==json.load(open(H/'export-receipt.json'))['GLB_sha256']
def read(dir,name):
 m=PosedGLB(dir/(name+'.glb'));p=m.doc['meshes'][0]['primitives'][0];at=p['attributes'];v=m.array(at['_SOURCE_VERTEX_ID']).ravel().astype(int);I=m.array(p['indices']).ravel().reshape(-1,3).astype(int)
 lin=np.load(dir/(name+'-lineage.npz'));assert np.array_equal(v,lin['render_source_vertex']) and np.array_equal(v[I],lin['physical_source_F'])
 sid,first,rev=np.unique(v,return_index=True,return_inverse=True)
 return m,p,at,v,I,sid,first,rev[I],lin['physical_source_face']
s=read(O,'PC-original-copy');c=read(A,'C-12126')
sm,sp,sa,sv,sI,si,sfirst,sF,sfaces=s;cm,cp,ca,cv,cI,ci,cfirst,cF,cfaces=c
pos=np.searchsorted(si,cv);assert np.array_equal(si[pos],cv)
M=sfirst[pos];assert len(cF)==12126 and len(ci)==6132
assert np.array_equal(cm.array(ca['POSITION']),sm.array(sa['POSITION'])[M])
# All surviving native skin and every independent relative position/normal target.
for name in ['JOINTS_0','WEIGHTS_0']:assert np.array_equal(cm.array(ca[name]),sm.array(sa[name])[M])
assert len(sp['targets'])==len(cp['targets'])==98
for a,b in zip(sp['targets'],cp['targets']):
 for key in ('POSITION','NORMAL'):assert np.array_equal(cm.array(b[key]),sm.array(a[key])[M])
assert np.array_equal(cm.array(cm.doc['skins'][0]['inverseBindMatrices']),sm.array(sm.doc['skins'][0]['inverseBindMatrices']))
assert cm.doc['skins'][0]['joints']==sm.doc['skins'][0]['joints']
sfaceMap={int(n):i for i,n in enumerate(sfaces)}
first_vertex={}
for i,row in enumerate(sv[sI]):
 for k,x in enumerate(row):first_vertex.setdefault(int(x),int(sI[i,k]))
# Use source-native physical face and corner ownership; independent from original FBX converter.
mapped=[]
for i,face in enumerate(cfaces):
 j=sfaceMap[int(face)];row=[]
 for k,v in enumerate(cv[cI[i]]):
  q=int(sI[j,k]) if sv[sI[j,k]]==v else first_vertex[int(v)];row.append(q)
 mapped.append(row)
mapped=np.asarray(mapped)
for k in ['NORMAL','TEXCOORD_0','TEXCOORD_1','TEXCOORD_2','TEXCOORD_3']:
 assert np.array_equal(cm.array(ca[k])[cI],sm.array(sa[k])[mapped]),k
selection=np.load(A/'C-selection.npz');locks=np.flatnonzero(selection['locked']);prot=np.flatnonzero(selection['protected_faces'])
assert set(locks)<=set(ci) and set(prot)<=set(cfaces)
cand_by_id={int(n):i for i,n in enumerate(cfaces)}
for n in prot:assert np.array_equal(cv[cI[cand_by_id[int(n)]]],sv[sI[sfaceMap[int(n)]]])
source_match=np.searchsorted(si,ci);poses=[];states=list(r['states'])
def pose(m,state):
 if state=='rest':return m.parts()[0].points
 if state=='All_M_half':return m.parts(morphs={'All_M':.5})[0].points
 return m.parts(clip=state,time=1)[0].points
def pairids(P,F,ids):
 pair=exact(P,F,np.ones(len(F),bool))
 return set(map(tuple,np.sort(ids[pair],axis=1).tolist()))
for state in states:
 a=pose(sm,state)[sfirst];b=pose(cm,state)[cfirst];x=float(abs(a[source_match]-b).max());assert x==0
 x0=pairids(a,sF,sfaces);x1=pairids(b,cF,cfaces);assert x0==x1
 z=r['states'][state];assert len(x1)==z['C']['strict_pairs'] and z['C']['new_source_pair_ids']==z['C']['lost_source_pair_ids']==0
 assert z['A_original']==prev['state_metrics'][state]['PC-12126']
 poses.append({'state':state,'max_retained_pose_m':x,'source_strict_pairs':len(x0),'candidate_strict_pairs':len(x1),'new_pair_ids':0,'lost_pair_ids':0})
 print(state,len(x0),len(x1),flush=True)
# Direct scalar recompute: preserve actual prior A metrics, no fresh fitting or scoring.
summary={}
for k,name in [('A','A_original'),('C','C')]:
 rows=[z[name]for z in r['states'].values()]
 z={'mean_sampled_RMS_mm':statistics.mean(q['surface_vs_PC']['RMS_mm']for q in rows),'mean_mask_IoU':statistics.mean(v['IoU']for q in rows for v in q['silhouette_vs_PC'].values()),'mean_contour_px':statistics.mean(v['symmetric_contour_px']for q in rows for v in q['silhouette_vs_PC'].values())}
 assert max(abs(z[n]-r['aggregate'][k][n])for n in z)<1e-12
 summary[k]=z
gain=1-summary['C']['mean_sampled_RMS_mm']/summary['A']['mean_sampled_RMS_mm']
assert abs(gain-r['aggregate']['relative_RMS_gain'])<1e-12 and gain>=.1
res={'scope':'Independent owner read-only actual native GLB/lineage inspection, same strict geometric predicate and independent source-face mapping, all six sampled states. Scalar RMS/IoU/contour recomputed from sealed actual scores (no refit/rerender). Original A metrics exact earlier measured receipt. No swept or general whole model acceptance.',
 'source_sha256':sha(O/'PC-original-copy.glb'),'candidate_sha256':sha(A/'C-12126.glb'),'source_F':len(sF),'candidate_F':len(cF),'candidate_V':len(ci),
 'exact_locked_source_vertices':len(locks),'exact_protected_directed_faces':len(prot),'retained_positions_weights_morph_PN_channels':98,'four_UV_and_normal_corners_exact':True,'bind_joint_matrices_exact':True,'all_pose_pairs':poses,
 'aggregate':summary,'RMS_gain':gain,'source_metrics_replayed_from_receipt':True,'author_visual_receipt_separate':True,'seconds':time.monotonic()-t}
OUT.write_text(json.dumps(res,indent=2)+'\n');print('independent readback PASS',res['seconds'])
