"""Actual original known source native diagnostic t=1 used only to verify stock loader semantics."""
import json,sys,base64,numpy as np
from pathlib import Path
from mapped_motion import Source,TARGET
D=Path(__file__).resolve().parent;s=Source();g=s.g;clip='thigh20_knee60';t=1.;parts={q.name:q for q in g.parts(clip=clip,time=t)};place=g.world(moved=g._at_time(clip,t));M=np.array([place[j]for j in s.joints])@s.ib
x={};stats={};enc=lambda b:base64.b64encode(b).decode()
for n,i,p,J,W in s.actual_owners():
 ids=np.flatnonzero((W>0).sum(1)>4)
 if not len(ids):continue
 P=g.array(p['attributes']['POSITION'])[ids];j=J[ids,:4];w=W[ids,:4];w=w/w.sum(1,keepdims=True);L=np.einsum('vj,vjab->vab',w,M[j]);A=np.einsum('vab,vb->va',L[:,:3,:3],P)+L[:,:3,3];full=parts[n].points[ids];err=np.linalg.norm(A-full,axis=1)*1000
 x[n]={'mesh':g.nodes[i]['mesh'],'ids':ids.tolist(),'full':enc(np.ascontiguousarray(full,'<f4').tobytes()),'first4':enc(np.ascontiguousarray(A,'<f4').tobytes())}
 stats[n]={'source_actual_rows':len(ids),'actual_first4_vs_full8_max_mm':float(err.max()),'actual_first4_vs_full8_RMS_mm':float(np.sqrt(np.mean(err*err))),'actual_source_first4_are_strongest':bool(np.allclose(np.sort(W[ids,:4],axis=1),np.sort(W[ids],axis=1)[:,-4:],atol=1e-12,rtol=0))}
cfg={'asset':enc(TARGET.read_bytes()),'clip':clip,'time':t,'parts':x};p=Path(sys.argv[1]);p.joinpath('page.html').write_text('<!doctype html><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-preflight-bundle.js').read_text()+'</script>')
(D/'actual-stock-source-preflight-cpu.json').write_text(json.dumps({'scope':'Actual original source prior native diagnostic pose only, not source author motion/held new model. Actual full8 decoder and exactly original first4 normalized expected positions from actual source rig.', 'clip':clip,'time':t,'source_parts':stats},indent=2)+'\n')
print(stats)
