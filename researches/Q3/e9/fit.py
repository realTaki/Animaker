"""Actual native guide reuse, observation-only compact card and crescent.
This process accepts only the frozen eight control stations and two endpoints.
"""
from pathlib import Path
import argparse,hashlib,json,time,resource,numpy as np
from scipy.interpolate import PchipInterpolator
ROOT=Path(__file__).resolve().parent
cfg=json.loads((ROOT/'config.json').read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def edit(P,t,vector):
 a=np.clip((t-cfg['edit']['start'])/(1-cfg['edit']['start']),0,1)
 return P+(a*a*(3-2*a))[:,None]*vector
def geometry(o,arm):
 N=o['N'];T=(np.arange(N)+1)/(N+1);root=np.asarray(o['root'],float);tip=np.asarray(o['tip'],float);X=np.asarray(o['points_L_R_F_B'],float)
 ts=np.r_[0,o['observed_t'],1];assert len(ts)==10 and np.all(np.diff(ts)>0)
 # same exact available packet, different representation scalar usage.
 q=np.concatenate([np.broadcast_to(root,(1,4,3)),X,np.broadcast_to(tip,(1,4,3))])
 a=PchipInterpolator(ts,q,axis=0)(T);L,R,F,B=a.transpose(1,0,2);M=(L+R)/2;w=(R-L)/2
 if arm=='B':
  # An intentional open double-sided guide strip; not a closed volume.
  RING=np.stack([L,R],1);around=2;fl=[]
  fl.append([0,1,2])
  for k in range(N-1):
   a=1+k*2;b=a+2;fl.extend([[a,a+1,b],[a+1,b+1,b]])
  a=1+(N-1)*2;fl.append([a,a+1,N*2+1]);uv=np.tile([[0.,0.],[1.,0.]],(N,1));uv[:,1]=np.repeat(T,2)
 elif arm=='C':
  around=12;th=np.arange(12)*np.pi/6;u=-np.cos(th);c=(F+B)/2-M;d=(F-B)/2
  RING=M[:,None]+w[:,None]*u[None,:,None]+c[:,None]*np.maximum(0.,1-u*u)[None,:,None]**1.2+d[:,None]*np.sin(th)[None,:,None]
  fl=[]
  for j in range(12):fl.append([0,1+(j+1)%12,1+j])
  for k in range(N-1):
   a=1+k*12;b=a+12
   for j in range(12):
    i=(j+1)%12;fl.extend([[a+j,a+i,b+j],[a+i,b+i,b+j]])
  a=1+(N-1)*12
  for j in range(12):fl.append([a+j,a+(j+1)%12,N*12+1])
  uv=np.c_[np.tile((u+1)/2,N),np.repeat(T,12)]
 else:raise ValueError(arm)
 p=np.vstack([root,RING.reshape(-1,3),tip]);f=np.asarray(fl,int);uv=np.vstack([[.5,0],uv,[.5,1.]])
 if arm=='C' and np.einsum('ij,ij->i',p[f[:,0]],np.cross(p[f[:,1]],p[f[:,2]])).sum()<0:f=f[:,::-1]
 assert len(f)<=o['native_triangle_cap']
 vt=np.r_[0,np.repeat(T,around),1]
 E=edit(p,vt,np.asarray(o['edit_vector']))
 # Same vertex order/indices/UV and untouched proximal region by analytic support.
 p=p.astype(np.float32).astype(float);E=E.astype(np.float32).astype(float);uv=uv.astype(np.float32)
 return p,E,f,uv,vt
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--observations',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 packet=json.loads(a.observations.read_text());assert packet['schema']=='q3.e9.observed-8' and packet['config_sha']==sha(ROOT/'config.json')
 assert len(packet['locks'])==6
 a.out.mkdir(parents=True,exist_ok=False);rows=[]
 for arm in ['B','C']:
  for o in packet['locks']:
   assert len(o['observed_ring_indices'])==8 and set(o)=={'id','role','native_name','N','native_triangle_cap','H','observed_ring_indices','observed_t','points_L_R_F_B','root','tip','camera_center','camera_span','edit_vector'}
   times=[];p,e,f,u,t=geometry(o,arm)
   for _ in range(cfg['timing_warm_repeats']):
    start=time.perf_counter_ns();z=geometry(o,arm);times.append((time.perf_counter_ns()-start)*1e-6)
    assert all(np.array_equal(x,y)for x,y in zip(z,(p,e,f,u,t)))
   path=a.out/f'{o["id"]}-{arm}.npz';np.savez_compressed(path,rest=p,edited=e,F=f,UV=u,t=t)
   rows.append({'id':o['id'],'role':o['role'],'arm':arm,'V':len(p),'T':len(f),'active_scalar_input_coordinates':54 if arm=='B' else 102,'observed_ring_count':8,'input_packet_sha256':sha(a.observations),'npz_sha256':sha(path),'build_and_edit_warm_ms':times,'median_warm_ms':float(np.median(times)),'edited_vertex_count':int(np.any(p!=e,axis=1).sum()),'edit_parameter_vector_count':1})
 freeze={'protocol_sha256':sha(ROOT/'protocol.md'),'config_sha256':sha(ROOT/'config.json'),'fitter_sha256':sha(Path(__file__)),'observations_sha256':sha(a.observations),'rows':rows,'peak_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'fit_input_only':'observation packet (no eval-only data)'}
 (a.out/'freeze.json').write_text(json.dumps(freeze,indent=2)+'\n');print('Frozen',sha(a.out/'freeze.json'),[(r['id'],r['arm'],r['T'],round(r['median_warm_ms'],3))for r in rows])
if __name__=='__main__':main()
