"""Only known rim and original train-visible exterior faces; no target interior coordinates used."""
import hashlib,json
from pathlib import Path
import numpy as np
import render
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def crosses(Q):
 def c(a,b,d):e=b-a;f=d-a;return e[0]*f[1]-e[1]*f[0]
 n=len(Q);return [(i,j)for i in range(n)for j in range(i+2,n)if (j+1)%n!=i and c(Q[i],Q[(i+1)%n],Q[j])*c(Q[i],Q[(i+1)%n],Q[(j+1)%n])<-1e-20 and c(Q[j],Q[(j+1)%n],Q[i])*c(Q[j],Q[(j+1)%n],Q[(i+1)%n])<-1e-20]
def main():
 z=np.load(D/'observation/rim-rig.npz');n=np.load(D/'observation/exterior-tangent.npz');a=np.load(D/'eval-private/source.npz');ok=n['visible_pixels'].max(1)>=4
 rim=z['rim_P']-z['origin'];CP=a['context_P'];CF=a['context_F'];tn=render.unit(np.cross(CP[CF[:,1]]-CP[CF[:,0]],CP[CF[:,2]]-CP[CF[:,0]]))
 def key(x):return tuple(np.rint(x*1e9).astype('i8'))
 E={}
 for ii,f in enumerate(CF):
  for u,v in zip(f,np.roll(f,-1)):E.setdefault(tuple(sorted((key(CP[u]),key(CP[v])))),[]).append(ii)
 # Read exterior normal only when original actual train-view raster independently qualified that face visibility.
 N=np.zeros((len(rim),3))
 for k,(i,j)in enumerate(n['edge']):
  if not ok[k]:continue
  r=E[tuple(sorted((key(rim[i]),key(rim[j]))))];assert len(r)==1;N[k]=tn[r[0]]
 old=n['qualified'];assert np.array_equal((N@z['chart_basis'])[:,2]>=.25,old)
 rows=[]
 for y,p in [(45,0),(40,5)]:
  B=render.basis(y,p);Q=(rim@B)[:,:2];normal=N@B;eligible=ok&(normal[:,2]>=.25);x=crosses(Q)
  rows.append({'yaw_deg':y,'pitch_deg':p,'proper_projected_boundary_crossings':len(x),'visible_exterior_faces':int(ok.sum()),'qualified_tangent_edges':int(eligible.sum()),'total_rim_edges':len(rim),'qualified_fraction':float(eligible.mean()),'required_count':int(np.ceil(.7*len(rim))),'simple_chart_pass':not x,'tangent_support_pass':float(eligible.mean())>=.70})
 assert rows[0]['proper_projected_boundary_crossings']==3 and rows[0]['qualified_tangent_edges']==40
 assert rows[1]['proper_projected_boundary_crossings']==0 and rows[1]['qualified_tangent_edges']==38
 out={'original_prereg_sha':sha(D/'prereg.sha256'),'original_failed_prefit_log_sha':sha(D/'fit.log'),'repair_protocol_sha':sha(D/'rechart-protocol.md'),'source_receipt_sha':sha(D/'source-receipt.json'),'source_observation_packet_sha':sha(D/'observation/packet.json'),'actual_native_source_sha':json.load(open(D/'source-receipt.json'))['source_sha'],'qualification':rows,'status':'Stopped before chart construction, no A/C optimization or held evaluation: original chart boundary crossed; only authorized repaired chart is simple but has insufficient observed exterior tangent support.','candidate_files_created':False,'held_evaluation_run':False,'fit_solver_runs':0}
 assert not any((D/s).exists()for s in ['A-geometry.npz','C-geometry.npz','A.glb','C.glb','evaluation','shared-chart-private.npz'])
 (D/'qualification-result.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
