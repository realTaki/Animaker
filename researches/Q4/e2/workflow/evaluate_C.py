"""Read actual ordinary C GLB, use identical finite-pose metrics and compare A."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from study import GLB,SIDES,sha,save
def area(p,f):return .5*np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1)
def blend(k,i,u):return k[i]*(1-u)+k[i+1]*u
def point_triangle_dist(p,v,f):
 a,b,c=v[f].transpose(1,0,2);e=b-a;h=c-a;n=np.cross(e,h);n2=(n*n).sum(1);ret=[]
 for x in p:
  d=x-a;u=(d*n).sum(1);dist=np.divide(u*u,n2,out=np.full_like(n2,np.inf),where=n2>1e-25)
  w=d-n*np.divide(u,n2,out=np.zeros_like(n2),where=n2>1e-25)[:,None]
  ee=(e*e).sum(1);hh=(h*h).sum(1);eh=(e*h).sum(1);det=ee*hh-eh*eh;we=(w*e).sum(1);wh=(w*h).sum(1)
  s=np.divide(hh*we-eh*wh,det,out=np.full_like(det,-1),where=det>1e-25);t=np.divide(ee*wh-eh*we,det,out=np.full_like(det,-1),where=det>1e-25)
  dist[(s<0)|(t<0)|(s+t>1)]=np.inf
  for p0,p1 in [(a,b),(b,c),(c,a)]:
   z=p1-p0;j=x-p0;u=np.clip(np.divide((j*z).sum(1),(z*z).sum(1),out=np.zeros(len(z)),where=(z*z).sum(1)>1e-25),0,1);dist=np.minimum(dist,((j-u[:,None]*z)**2).sum(1))
  ret.append(float(np.sqrt(dist.min())*1000))
 return np.asarray(ret)
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--qa',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.qa));from strict_crossing_gate import exact,cross_exact
 d=a.run;fr=json.loads((d/'freeze.json').read_text());cf=json.loads((d/'C-freeze.json').read_text());assert cf['C_glb_sha']==sha(d/'C.glb') and cf['A_B_freeze_sha']==sha(d/'freeze.json')
 raw=np.load(d/'decoded/private-pose-audit.npz');build=np.load(d/'private-C-build.npz');g=GLB(d/'C.glb');gB=GLB(d/'B.glb')
 assert g.b[:gB.old]==gB.b and g.j['animations']==gB.j['animations'] and g.j['materials']==gB.j['materials']
 base=json.loads((d/'decoded/result.json').read_text());prior={(r['side'],r['phase'],r['t'],r['arm']):r for r in base['rows']}
 rows=[];read=[]
 for side,ids in enumerate(SIDES):
  _,up,lo,op,water,l1,l2,l3,lash=ids;F=raw[f'F{side}'];A=raw[f'A{side}'];B=raw[f'B{side}'];C=np.zeros_like(A);seen=np.zeros(len(A[0]),bool);start=0;gap=0
  for ni,count in zip(fr['split'][side]['B_nodes'],fr['split'][side]['triangles']):
   z=F[start:start+count];vi=np.unique(z);k,f=g.data(ni);assert np.array_equal(np.searchsorted(vi,z),f)
   m=seen[vi]
   if m.any():gap=max(gap,float(np.linalg.norm(C[:,vi[m]]-k[:,m],axis=2).max()))
   C[:,vi]=k;seen[vi]=True;start+=count
  assert seen.all() and np.array_equal(C[0],A[0]) and gap==0
  err=float(np.max(np.abs(C-build[f'C{side}'])));assert err<7e-8
  read.append({'side':side,'actual_root_gap_mm':gap*1000,'max_abs_to_float64_build_m':err})
  for ni in [up,lo,op,water,l1,l2,l3]:
   k,f=g.data(ni)
   if ni==op:k=np.repeat(k,5,axis=0)
   assert np.array_equal(k,raw[f'common{ni}']) and np.array_equal(f,raw[f'commonF{ni}'])
  a0=area(A[0],F);cl=raw[f'Fclump{side}'];R=raw[f'root{side}'];common=[(ni,raw[f'common{ni}'],raw[f'commonF{ni}']) for ni in [up,lo,op,water,l1,l2,l3]]
  for phase,n in [('blink',18),('smile',6)]:
   for j in range(n+1):
    t=j/n;s=t*3 if phase=='blink' else 3+t;k=min(3,int(s));u=s-k
    pC=blend(C,k,u);pA=blend(A,k,u);pB=blend(B,k,u);ar=area(pC,F);rr=ar/np.maximum(a0,1e-30);cs=exact(pC,F,np.ones(len(F),bool));cross={}
    for ni,pv,f in common:cross[str(ni)]=int(len(cross_exact(pC,F,blend(pv,k,u),f)))
    pv=blend(common[0][1],k,u);ff=common[0][2]
    rA=point_triangle_dist(pA[R],pv,ff);rB=point_triangle_dist(pB[R],pv,ff);rC=point_triangle_dist(pC[R],pv,ff)
    r={'side':side,'phase':phase,'t':t,'arm':'C','root_gap_mm':gap*1000,'clump_p10_area_ratio':float(np.percentile(rr[cl],10)),'clump_near_collapse':int(np.sum(rr[cl]<.1)),'degenerate':int(np.sum(ar<1e-12)),'self_strict_pairs':int(len(cs)),'other_strict_pairs':cross,'total_strict_pairs':int(len(cs)+sum(cross.values())),'actual_root_to_upper_lid_p95_mm':{'A':float(np.percentile(rA,95)),'B':float(np.percentile(rB,95)),'C':float(np.percentile(rC,95))}}
    rows.append(r)
    if j%6==0:print(side,phase,j,flush=True)
 # Finite-q gates all baseline comparisons, including duplicate closed in smile roster.
 def paired(key):return all(r[key]<=prior[(r['side'],r['phase'],r['t'],'A')][key] for r in rows)
 gates={'neutral_exact':True,'seam_gap':all(r['root_gap_mm']<=.001 for r in rows),'collapse_noninferior_every_pose':paired('clump_near_collapse'),'self_noninferior_every_pose':paired('self_strict_pairs'),'strict_noninferior_every_pose':paired('total_strict_pairs'),'degenerate_noninferior_every_pose':paired('degenerate'),'physical_root_p95_excess_mm':all(r['actual_root_to_upper_lid_p95_mm']['C']<=r['actual_root_to_upper_lid_p95_mm']['A']+1 for r in rows)}
 summ={}
 for phase in ['blink','smile']:
  r=[r for r in rows if r['phase']==phase and (phase=='smile' or r['t']>0)];summ[phase]={'mean_clump_near_collapse':float(np.mean([z['clump_near_collapse'] for z in r])),'mean_clump_p10_area_ratio':float(np.mean([z['clump_p10_area_ratio'] for z in r])),'sum_strict':sum(z['total_strict_pairs'] for z in r),'sum_self':sum(z['self_strict_pairs'] for z in r),'max_degenerate':max(z['degenerate'] for z in r),'max_root_to_lid_p95_excess_mm':max(z['actual_root_to_upper_lid_p95_mm']['C']-z['actual_root_to_upper_lid_p95_mm']['A'] for z in r)}
 save(d/'C-result.json',{'C_freeze_sha':sha(d/'C-freeze.json'),'actual_A_B_result_sha':sha(d/'decoded/result.json'),'readback':read,'rows':rows,'summary':summ,'numeric_gates':gates,'numeric_all_pass':all(gates.values())})
 print(json.dumps({'summary':summ,'gates':gates},indent=2))
if __name__=='__main__':main()
