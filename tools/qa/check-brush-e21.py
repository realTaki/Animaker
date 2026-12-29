"""Exact external evidence replay of e21 B; local editability only.
No fitting, context or new held evaluation. No raw arrays/assets written.
"""
import argparse,hashlib,collections,json,sys,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
EXPECTED={
 'protocol.md':'4f25ae0d7f97ae1afc1ffa6c57206d4d7fa1b973aaade9888e8c4e7ccd5d77e7',
 'fit.py':'4219a09291148ea3d86a49d2e15a5c4a7a046bbd6cbc5f31819755bc63bd614f',
 'fit-receipt.json':'74914d5fbf7e8ae777e8424faa382f2fb98dc42623e2438581994341e56a4034',
 'candidate-freeze.json':'cb13162ce2b5c3e7309949d969360c5f32f8922eddfce65b23bde13e89e77656',
 'evaluation-receipt.json':'6a9afc4ade93cd54fbf8a16bea1a4cc99742b590a29c144312202b13a67c9973',
 'observations/observed-controls.json':'8110726f176644f52d82fa9ae50633d44a1c877e2ae302067eade2e5b406d6db'
}
def sha(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrayhash(a,dtype):
 return hashlib.sha256(np.asarray(a,dtype=dtype).tobytes(order='C')).hexdigest()
def topology(P,I,exact):
 t=P[I];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);areas=np.linalg.norm(N,axis=1)*.5
 E=collections.Counter(tuple(sorted((int(a),int(b))))for f in I for a,b in zip(f,np.roll(f,-1)))
 D=collections.Counter((int(a),int(b))for f in I for a,b in zip(f,np.roll(f,-1)))
 q=t-P.mean(0);v=float(np.einsum('ij,ij->i',q[:,0],np.cross(q[:,1],q[:,2])).sum()/6)
 return {'V':len(P),'T':len(I),'Euler':len(P)-len(E)+len(I),'boundary':sum(n==1 for n in E.values()),'nonmanifold':sum(n>2 for n in E.values()),'sameDirected':sum(n>1 for n in D.values()),'degenerate':int((areas<1e-12).sum()),'minFacetAreaMm2':float(areas.min()*1e6),'signedVolumeM3':v,'strictSelf':len(exact(P,I,np.ones(len(I),bool)))}
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--study',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 a.repo=a.repo.resolve();a.study=a.study.resolve()
 for name,h in EXPECTED.items():assert sha(a.study/name)==h,name
 sys.path.insert(0,str(a.repo/'base/qa'));from strict_crossing_gate import exact,mesh
 obs=(a.study/'observations/observed-controls.json').read_bytes()
 # Independent Node reads the sealed actual observation-only file, not truth/candidate P.
 out=json.loads(subprocess.check_output(['node',str(HERE/'brush-e21-run.mjs')],input=obs))
 fit=json.loads((a.study/'fit-receipt.json').read_text());held=json.loads((a.study/'evaluation-receipt.json').read_text());freeze=json.loads((a.study/'candidate-freeze.json').read_text())
 assert held['frozenCandidatesSHA']==EXPECTED['candidate-freeze.json']
 rows={};edit=None
 for name,r in out['locks'].items():
  f=a.study/'private-candidates'/f'{name}-B.npz';g=f.with_suffix('.glb')
  assert sha(f)==freeze['candidates'][str(f.relative_to(a.study))]==fit['arms'][name]['B']['candidatePhysicalSHA']
  assert sha(g)==freeze['candidates'][str(g.relative_to(a.study))]==fit['arms'][name]['B']['standardGLBSha']
  src=np.load(f,allow_pickle=False);P=np.asarray(r['P'],dtype='f4').astype(float);I=np.asarray(r['I'],dtype=np.int64)
  assert len(P)==130 and len(I)==256 and np.isfinite(P).all()
  assert np.array_equal(P,src['P']) and np.array_equal(I,src['I']), (name,np.max(np.abs(P-src['P'])),int(np.sum(I!=src['I'])))
  _,pg,ig,_=mesh(g,name,0);assert np.array_equal(pg[ig],P[I])
  prop=topology(P,I,exact)
  recorded=fit['arms'][name]['B']['geometry']
  assert all(prop[k]==recorded[k] for k in ('V','T','Euler','boundary','nonmanifold','sameDirected','degenerate','strictSelf'))
  assert abs(prop['signedVolumeM3']-recorded['signedVolumeM3'])<1e-15
  Q=np.asarray(r['Q']);R=P[:128].reshape(16,8,3);lo=Q[:,:3].copy();hi=lo.copy();lo[:,[0,2]]-=Q[:,3:];hi[:,[0,2]]+=Q[:,3:]
  err=float(max(np.max(abs(lo-R.min(1))),np.max(abs(hi-R.max(1)))))
  assert err<2e-7 and np.array_equal(P[-2:],Q[[0,-1],:3].astype('f4').astype(float))
  ev=held['perLock'][name];B=ev['arms']['B'];A=ev['arms']['A'];gates=ev['comparisons']['AToB']
  assert not gates['trueP95Gain10pct'] and not gates['physicalAndContext']
  rows[name]={'frozen_npz_sha256':sha(f),'frozen_glb_sha256':sha(g),'float32_P_sha256':arrayhash(P,'<f4'),'int64_I_sha256':arrayhash(I,'<i8'),'P_I_numerically_exact':True,'GLB_triangle_corner_P_exact':True,'support_max_error_mm':err*1000,'physical':prop,'historical_original_held':{'A_IoU':A['heldIoUMean'],'B_IoU':B['heldIoUMean'],'A_true_p95_mm':A['trueMeanDirectionalP95Mm'],'B_true_p95_mm':B['trueMeanDirectionalP95Mm'],'A_normal_mean_deg':A['heldNormalMeanDeg'],'B_normal_mean_deg':B['heldNormalMeanDeg'],'B_strict_context_pairs':B['contact']['strictPairs'],'B_off_root_pairs':B['contact']['offRootStrictPairs'],'gates':gates,'full_pass':all(gates.values())}}
  if name=='front-edge-1':
   edit=np.asarray(r['localEdit'],dtype='f4').astype(float)
   changed=np.flatnonzero(np.any(P!=edit,axis=1))
   assert changed.tolist()==[8*8+1,8*8+2,8*8+3]
   A8=P[:128].reshape(16,8,3);B8=edit[:128].reshape(16,8,3)
   assert np.array_equal(A8.min(1),B8.min(1)) and np.array_equal(A8.max(1),B8.max(1))
   e=topology(edit,I,exact)
   assert all(e[k]==prop[k] for k in ('V','T','Euler','boundary','nonmanifold','sameDirected','degenerate','strictSelf'))
   assert e['signedVolumeM3']>0
   local={'scope':'One deliberately authored local ridge translation; no source-fit/candidate promotion; no retained-groom context or held recomputation. Only the unskinned isolated diagnostic geometry is checked.','station':8,'normalized_ridgeX_before':0.,'normalized_ridgeX_after':.15,'changed_vertices':len(changed),'exact_other_vertices':int(len(P)-len(changed)),'physical_indices_exact':True,'all_station_axis_extrema_exact':True,'both_caps_exact':bool(np.array_equal(P[-2:],edit[-2:])),'max_movement_mm':float(np.linalg.norm(P-edit,axis=1).max()*1e3),'physical_after':e,'physical_before':prop,'new_isolated_self_pairs':0,'context_tested':False,'held_tested':False}
   actual=(P,edit,I,Q,int(r['axis']),int(r['minor']),int(r['sign']))
 assert len(rows)==3 and all(not x['historical_original_held']['full_pass'] for x in rows.values())
 # One visual: analytic function examples explicitly labeled, then actual
 # B piece geometry and fixed local ridge edit. No raw coordinates exported.
 a.out.mkdir(parents=True,exist_ok=False)
 P,E,I,Q,axis,minor,sign=actual;fig,ax=plt.subplots(2,2,figsize=(12.5,8.8),facecolor='#f5f3ef')
 X=out['examples'];t=np.asarray(X['t'])
 c=ax[0,0];c.plot(t,np.asarray(X['pointed'])*1e3,label='Pointed at both ends',color='#297d91',lw=2);c.plot(t,np.asarray(X['broad'])*1e3,label='Broad root → point',color='#db8927',lw=2);c.plot(t,np.asarray(X['depth'])*1e3,label='Independent half-depth',color='#955ba5',lw=2)
 c.set_title('Editable envelopes · analytic examples',fontweight='bold');c.set_xlabel('Root → tip parameter');c.set_ylabel('Half extent (mm)');c.legend(fontsize=8)
 c=ax[0,1]
 for s,color,label in ((out['section'],'#444d57','Faceted flat back (e21 B)'),(X['smooth'],'#de8b25','Smooth biased flat back'),(X['lens'],'#297d91','Smooth symmetric lens')):
  x=np.asarray([*s,s[0]]);c.plot(x[:,0],x[:,1],color=color,label=label,lw=1.8)
 c.set_aspect('equal',adjustable='datalim');c.set_xlabel('Width coordinate');c.set_ylabel('Depth coordinate');c.set_title('Cross-section families · analytic examples',fontweight='bold');c.legend(fontsize=8)
 c=ax[1,0];c.triplot(P[:,axis]*1e3,P[:,1]*1e3,I,color='#8c939e',lw=.5)
 c.plot(Q[:,axis]*1e3,Q[:,1]*1e3,color='#263f52',lw=1.8,label='Frozen observed centerline')
 j=8;v=P[j*8:(j+1)*8]
 c.scatter(v[:,axis]*1e3,v[:,1]*1e3,c='#de8b25',s=16)
 c.set_aspect('equal',adjustable='datalim');c.set_xlabel('Broad axis (mm)');c.set_ylabel('Y (mm)');c.set_title('Actual Akane front-edge-1 B · exact replay',fontweight='bold');c.legend(fontsize=8)
 c=ax[1,1];a0=P[j*8:(j+1)*8]-Q[j,:3];b0=E[j*8:(j+1)*8]-Q[j,:3]
 for s,col,label in ((a0,'#444d57','Frozen original'),(b0,'#de8b25','Local ridge edit')):
  x=np.vstack((s,s[0]));c.plot(x[:,axis]*1e3,x[:,minor]*sign*1e3,color=col,lw=2,label=label);c.scatter(s[:,axis]*1e3,s[:,minor]*sign*1e3,color=col,s=15)
 for x,y in zip(a0,b0):
  if np.any(x!=y):c.plot([x[axis]*1e3,y[axis]*1e3],[x[minor]*sign*1e3,y[minor]*sign*1e3],color='#bb4268',ls='--',lw=1.4)
 c.set_aspect('equal',adjustable='datalim');c.set_xlabel('Broad axis (mm)');c.set_ylabel('Outward depth (mm)');c.set_title('Actual station 8 · only 3 front points move',fontweight='bold');c.legend(fontsize=8)
 for c in ax.flat:c.grid(alpha=.2)
 fig.suptitle('Editable brush profiles · math and actual native-observation replay',fontsize=16,fontweight='bold',color='#20394b')
 fig.text(.5,.02,'Exact e21 B mesh reproduction ≠ art pass. Original held 3D and context fail; local editability only.',ha='center',fontsize=10)
 fig.tight_layout(rect=[0,.05,1,.94]);fig.savefig(a.out/'brush-math-native.png',dpi=135);plt.close(fig)
 rec={'scope':'Generic brush-math API qualification and exact previously frozen actual e21 B geometry replay. NOT a new e, raw-model distribution, fresh fit, held evaluation, or local edit approval.','source':'Original CC0 Akane PC1.1 FBX geometry (known source in historical e21; not read by this replay), SHA6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926 creator https://booth.pm/ja/items/8861598. Fitter observations from actual native orthogonal masks only.','pinned_historical_input_sha256':EXPECTED,'implementation_sha256':{s:sha(HERE/'../../base/model'/s)for s in ('brush-math.mjs','curve-math.mjs','surface-math.mjs')},'strict_gate_sha256':sha(a.repo/'base/qa/strict_crossing_gate.py'),'frozen_B_replay':rows,'local_edit':local,'actual_plot_sha256':sha(a.out/'brush-math-native.png')}
 (a.out/'brush-math-native-result.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
 print(json.dumps(rec,indent=2))
if __name__=='__main__':main()
