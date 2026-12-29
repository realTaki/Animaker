"""Actual source-only cross-section loop and observation occupancy qualification (no candidate)."""
import numpy as np,json,sys
from pathlib import Path
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.signal import find_peaks
D=np.load('${ANIMAKE_HAIR_SOURCE_QUALIFICATION}/private-native-hair.npz');P=D['P']*1000;F=D['F'];L=D['physical_label'];G=F[L==2];p=P[np.unique(G)]
# Helpers imported from previously recorded immutable source scout; no outcomes modified.
ns={};exec(Path('scout.py').read_text().split('out={}')[0],ns);cut=ns['cut'];env=ns['env']
r=[]
for i,y in enumerate(np.linspace(p[:,1].min(),p[:,1].max(),19)[2:-2]):
 s=cut(P,G,y);v,iv=np.unique(np.round(s.reshape(-1,2),5),axis=0,return_inverse=True);edge=iv.reshape(-1,2);n,labels=connected_components(coo_matrix((np.ones(len(edge)),tuple(edge.T)),shape=(len(v),len(v))).tocsr(),directed=False);degree=np.bincount(edge.ravel(),minlength=len(v));z=env(s,0);r.append({'section_index':i,'num_loops':n,'closed_degree2_loops':sum(bool(np.all(degree[labels==j]==2))for j in range(n)),'native_valley_depth_mm':float(z[0]),'peak_gap_mm':float(z[1])})
sys.path.insert(0,'${ANIMAKE_HISTORICAL_REPO_ROOT}/base/qa');from render_views import Camera,raster
P/=1000;p/=1000;c=(p.min(0)+p.max(0))/2;span=max(np.ptp(p,axis=0))*1.2;observations=[]
for yaw in [0,45,315]:
 cam=Camera(c,span,yaw,0,size=(512,512));h,_,_=raster(cam(P),G,cam.size,False);m=h>=0;rows=np.where(m.any(1))[0];nr=[1+sum(np.diff(np.where(m[y])[0])>1)for y in rows];observations.append({'yaw':yaw,'nonempty_rows':len(rows),'multirow':int(sum(x>1 for x in nr)),'two_run_rows':int(sum(x==2 for x in nr))})
Path('source-section-topology.json').write_text(json.dumps({'source_sha256':'68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409','mass':2,'source_only_native_sections':r,'observed_isolate_masks':observations},indent=2))
