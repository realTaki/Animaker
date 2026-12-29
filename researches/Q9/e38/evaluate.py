"""Actual full8 independent evaluator and source-relative native source/A/B physical checks."""
import json,time,sys,copy
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from mapped_motion import *
from export_native import matrix,native_label,roster,Appender
from posed_glb import join,PosedGLB
from strict_crossing_gate import exact,cross_exact
sys.path.insert(0,'${ANIMAKE_RASTER_BUILD_ROOT}')
from render import render
norm=lambda x:np.linalg.norm(x,axis=-1)
def independent(g,p,M):
 at=p['attributes'];P=g.array(at['POSITION']);N=g.array(at['NORMAL']);S=sum(k.startswith('WEIGHTS_')for k in at);J=np.hstack([g.array(at[f'JOINTS_{i}'])for i in range(S)]).astype(int);W=np.hstack([g.array(at[f'WEIGHTS_{i}'])for i in range(S)]);W=W/W.sum(1,keepdims=True);X=np.zeros_like(P);V=np.zeros_like(N)
 for k in range(J.shape[1]):
  L=M[J[:,k],:3,:3];T=M[J[:,k],:3,3];X+=W[:,k,None]*(np.einsum('vab,vb->va',L,P)+T);V+=W[:,k,None]*np.einsum('vab,vb->va',L,N)
 z=norm(V)
 if np.min(z)<=1e-10 or not np.isfinite(z).all():raise RuntimeError('actual source singular normal')
 return X,V/z[:,None],W
def ang(a,b):
 # atan2 cross avoids roundoff near exact aligned unit vectors.
 return np.rad2deg(np.arctan2(norm(np.cross(a,b)),np.sum(a*b,axis=1)))
def broad(Ta,Tb):return ((Tb.max(1)>=Ta.min((0,1)))&(Tb.min(1)<=Ta.max((0,1)))).all(1)
def cross_selected(A,F,B,G,sa,sb):
 ta=A[F];tb=B[G];out=set()
 if sa is not None and sa.any():
  ok=broad(ta[sa],tb)
  if ok.any():
   aa=sa&broad(tb[ok],ta)
   if aa.any():out.update(map(tuple,cross_exact(A,F,B,G,selected_a=aa,selected_b=ok).tolist()))
 if sb is not None and sb.any():
  ok=broad(tb[sb],ta)
  if ok.any():
   bb=sb&broad(ta[ok],tb)
   if bb.any():out.update(map(tuple,cross_exact(B,G,A,F,selected_a=bb,selected_b=ok)[:,::-1].tolist()))
 return out
def contacts(parts,phy,sel):
 out={}
 for n,S in sel.items():
  ix,G=phy[n];X=parts[n].points[ix];q=exact(X,G,S)
  if len(q):out[(n,n)]=set(map(tuple,q.tolist()))
 names=list(parts)
 for i,n in enumerate(names):
  for k in names[i+1:]:
   if n not in sel and k not in sel:continue
   A=parts[n];B=parts[k];q=cross_selected(A.points,A.triangles,B.points,B.triangles,sel.get(n),sel.get(k))
   if q:out[(n,k)]=q
 return out
def count(z):return sum(len(x)for x in z.values())
def named(z):return {' | '.join(n):len(v)for n,v in sorted(z.items())}
def ids(z):return {' | '.join(n):sorted([list(x)for x in v])for n,v in sorted(z.items())}
def novelty(a,b):return {n:v-a.get(n,set())for n,v in b.items()if v-a.get(n,set())}
def static_snapshot(g,parts,normal,name):
 a=Appender(g);nodes=[]
 for i,k,n,p in g.surfaces():
  assert k==0;mi=g.nodes[i]['mesh'];pr=a.doc['meshes'][mi]['primitives'][0];at=pr['attributes'];at['POSITION']=a.add(parts[n].points,'VEC3',5126,True);at['NORMAL']=a.add(normal[n],'VEC3',5126)
  for j in list(at):
   if j.startswith(('JOINTS_','WEIGHTS_')):at.pop(j)
  a.doc['nodes'][i]={'name':g.nodes[i]['name'],'mesh':mi};nodes.append(i)
 a.doc['scenes']=[{'nodes':nodes}];a.doc['scene']=0;a.doc.pop('animations',None);a.doc.pop('skins',None);path=D/f'private-static-{name}.glb';a.write(path)
 q=PosedGLB(path);r={x.name:x for x in q.parts()};assert list(r)==list(parts)
 mx=max(float(norm(r[n].points-x.points).max())*1000 for n,x in parts.items());return {'path':path.name,'sha256':SHA(path),'actual_full8_static_native_max_mm':mx}
def technical(parts,sel,center,span):
 P,F,O=join(list(parts.values()));new=np.zeros(len(F),'i4');start=0
 for n,p in parts.items():
  end=start+len(p.triangles)
  if n in sel:new[start:end][sel[n]]=1
  start=end
 out={}
 for yaw in (0,90):
  _,cl,wire,owner=render(P-np.array(center),F,yaw,0,span,480,new);x=np.repeat(cl[:,:,None],3,axis=2).astype(float);m=owner==1;x[m]=.45*x[m]+.55*np.array([80,176,198]);out[yaw]=Image.fromarray(np.uint8(x))
 return out
def main():
 start=time.time();s=Source();g={k:PosedGLB(D/file)for k,file in [('T','private-T-full8.glb'),('A','private-A.glb'),('B','private-B.glb')]}
 rawmap=np.load('${ANIMAKE_PRIOR_STOCKING_STUDY}/private/source-rawmap.npz');assert SHA(Path('${ANIMAKE_PRIOR_STOCKING_STUDY}/private/source-rawmap.npz'))=='8c7f6c7a0a65661b19742cfdad641367808f9fbdd14aee60c691885274a9b7e5'
 owners={};phy={};sel={};affected={}
 for n,i,p,J,W in s.actual_owners():
  r=(W>0).sum(1)>4;F=s.g.triangles(n,p);raw=rawmap[n.rsplit('/',1)[0]+'_raw'];_,ix,inv=np.unique(raw,return_index=True,return_inverse=True);phy[n]=(ix,inv[F],inv);affected[n]=r;owners[n]=i
  if r.any():sel[n]=r[F].any(1)
 assert sum(int(v.sum())for v in affected.values())==907 and [int(v.sum())for v in sel.values()]==[145,1631]
 st=[]
 for c,rs in roster(s).items():
  for j,r in enumerate(rs):
   st.extend([(native_label(c),r['key'],'held-key',j),(native_label(c),r['mid'],'held-midpoint',j)])
 st += [(None,0.,'control-bind',0)]+[(c,1.,'control-original',0)for c in ('thigh20_knee60','knee35','knee70','knee95')]
 stats=[];pairids=[];errors={k:[]for k in ('A','B')};normal={k:[]for k in ('A','B')};controls={k:[]for k in ('A','B')};gaps={k:[]for k in ('T','A','B')};nonother={'A':0.,'B':0.};independent_max=0.;stock={} ;figures={};snapshots={}
 # fixed visual camera shared across T/A/B; bind true full actual source bbox.
 original=s.g.parts();allP=np.vstack([z.points for z in original]);center=(allP.min(0)+allP.max(0))*.5;span=float((allP[:,1].max()-allP[:,1].min())*1.17)
 for c,tm,kind,j in st:
  if time.time()-start>600:raise SystemExit('STOP actual evaluation wall cap')
  pp={};nn={};state={};qparts={}
  for k,z in g.items():
   P={q.name:q for q in z.parts(clip=c,time=tm)};assert len(P)==6 and list(P)==list(owners);M=matrix(z,c,tm);nr={};rweights={}
   for i,h,n,p in z.surfaces():
    X,N,W=independent(z,p,M);er=float(norm(X-P[n].points).max())*1000;independent_max=max(independent_max,er)
    nr[n]=N;rweights[n]=W
    ix,G,iv=phy[n];gap=float(norm(P[n].points-P[n].points[ix[iv]]).max())*1000;gaps[k].append(gap)
   pp[k]=P;nn[k]=nr;qparts[k]=contacts(P,{n:(x[0],x[1])for n,x in phy.items()},sel)
  row={'clip':c,'time':tm,'phase':kind,'phase_index':j,'source_strict_count':count(qparts['T']),'source_strict_names':named(qparts['T']),'arms':{}}
  for k in ('A','B'):
   miss=[];ang0=[];dct={}
   for n,A in pp['T'].items():
    B=pp[k][n];assert np.array_equal(A.triangles,B.triangles)
    mm=norm(A.points-B.points)*1000;mask=affected[n];nonother[k]=max(nonother[k],float(mm[~mask].max())if (~mask).any()else 0.)
    if mask.any():
     aa=ang(nn['T'][n][mask],nn[k][n][mask]);miss.extend(mm[mask]);ang0.extend(aa);dct[n]={'raw_rows':int(mask.sum()),'RMS_mm':float(np.sqrt(np.mean(mm[mask]**2))),'max_mm':float(mm[mask].max()),'normal_p95_max_deg':np.percentile(aa,[95,100]).tolist()}
   y=np.array(miss);z=np.array(ang0);assert len(y)==907
   if kind.startswith('held'):errors[k].extend(y);normal[k].extend(z)
   else:controls[k].extend(y);normal[k].extend(z)
   novel=novelty(qparts['T'],qparts[k]);row['arms'][k]={'RMS_mm':float(np.sqrt(np.mean(y*y))),'max_mm':float(y.max()),'normal_p95_max_deg':np.percentile(z,[95,100]).tolist(),'actual_named_strict':named(qparts[k]),'actual_strict_total':count(qparts[k]),'actual_novel_total':count(novel),'actual_novel_names':named(novel),'source_owner_details':dct}
  stats.append(row);pairids.append({'clip':c,'time':tm,'phase':kind,'source_pairs':ids(qparts['T']),'A_pairs':ids(qparts['A']),'B_pairs':ids(qparts['B']),'A_novel':ids(novelty(qparts['T'],qparts['A'])),'B_novel':ids(novelty(qparts['T'],qparts['B']))})
  # Actual live stock independent CPU target arrays for all affected rows plus all owners' fixed sample rows.
  if True:
   r={}
   for arm in ('A','B'):
    r[arm]={}
    for n,z in pp[arm].items():
     mask=affected[n];ix0=np.unique(np.r_[np.flatnonzero(mask),np.flatnonzero(~mask)[[0,-1]]]);r[arm][n]={'ids':ix0.tolist(),'P':z.points[ix0].astype('f4').tolist()}
   stock[str(len(stats)-1)]=r
  if kind=='held-key' and (c,j)in [('Mapped_Pilot_Run_Loop',1),('Mapped_Pilot_Idle_Glove',2)]:
   nm='Run'if c.endswith('Run_Loop')else 'IdleGlove';snapshots[nm]={'state_index':len(stats)-1,'clip':c,'time':tm,**static_snapshot(g['T'],pp['T'],nn['T'],nm)}
   for k in ('T','A','B'):figures[nm,k]=technical(pp[k],sel,center,span)
  print(c,round(tm,4),kind,'RMS A/B',row['arms']['A']['RMS_mm'],row['arms']['B']['RMS_mm'],'strict T/A/B',row['source_strict_count'],row['arms']['A']['actual_strict_total'],row['arms']['B']['actual_strict_total'],'novel A/B',row['arms']['A']['actual_novel_total'],row['arms']['B']['actual_novel_total'],'sec',time.time()-start,flush=True)
  (D/'evaluation-progress.json').write_text(json.dumps(stats,indent=2)+'\n')
 H=[x for x in stats if x['phase'].startswith('held')];assert len(H)==32
 arm={}
 for k in ('A','B'):
  vec=np.array(errors[k]);na=np.array(normal[k]);rms=float(np.sqrt(np.mean(vec**2)));mp=float(vec.max());nc=np.percentile(na,[95,100]).tolist();cm=float(max(controls[k]))
  gates={'G1_integrity':nonother[k]==0.,'G2_position':rms<=.002 and mp<=.01 and cm<=.01 and independent_max<=.001,'G3_normals':nc[0]<=.01 and nc[1]<=.03,'G4_physical':all(r['arms'][k]['actual_novel_total']==0 and r['arms'][k]['actual_strict_total']<=r['source_strict_count']for r in stats)and max(gaps[k])<=.01 and max(gaps[k])<=max(gaps['T'])+.01}
  arm[k]={'actual_pooled_held_907_rows_RMS_mm':rms,'actual_pooled_held_max_mm':mp,'actual_control_max_mm':cm,'actual_normal_p95_max_deg':nc,'actual_held_source_strict_count':sum(r['source_strict_count']for r in H),'actual_held_candidate_strict_count':sum(r['arms'][k]['actual_strict_total']for r in H),'actual_held_novel':sum(r['arms'][k]['actual_novel_total']for r in H),'actual_all_state_novel':sum(r['arms'][k]['actual_novel_total']for r in stats),'actual_max_unaffected_world_mm':nonother[k],'actual_original_FBXDup_max_gap_mm':max(gaps[k]),'gates_without_comparative_stock_support':{k:bool(v)for k,v in gates.items()}}
 x=arm['A']['actual_pooled_held_907_rows_RMS_mm'];y=arm['B']['actual_pooled_held_907_rows_RMS_mm'];cmp=y<=.05*x if x>=.05 else y<=x+.001
 out={'original_source_sha256':SOURCE,'common_T_sha256':SHA(D/'private-T-full8.glb'),'native_A_sha256':SHA(D/'private-A.glb'),'native_B_sha256':SHA(D/'private-B.glb'),'actual_held_geometric_states':len(H),'actual_all_states':len(stats),'actual_all_source_owners':6,'actual_source_full8_independent_reader_max_mm':independent_max,'actual_source_FBXDup_max_gap_mm':max(gaps['T']),'actual_arms':arm,'G5_B_comparative':bool(cmp),'source_native_stock_snapshots':snapshots,'actual_fixed_camera':{'center':center.tolist(),'span':span,'yaws':[0,90]},'elapsed_s':time.time()-start,'states':stats}
 (D/'evaluation-result.json').write_text(json.dumps(out,indent=2)+'\n');(D/'actual-contact-identities.json').write_text(json.dumps(pairids,indent=2)+'\n');(D/'private-stock-expected.json').write_text(json.dumps(stock,separators=(',',':')))
 block=230;im=Image.new('RGB',(6*block+30,2*(block+35)+68),'white');draw=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',15);title=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',22)
 draw.text((12,9),'Actual full8 source T vs strongest4 A vs summed-class4 B',font=title,fill='black');draw.text((12,37),'Blue = same actual selected native original garment faces | same full context and fixed cameras',font=font,fill='black')
 for i,nm in enumerate(('Run','IdleGlove')):
  y=68+i*(block+35);draw.text((12,y),nm+' actual held source rotation-only retarget',font=font,fill='black')
  for j,yaw in enumerate((0,90)):
   for k,arm in enumerate(('T','A','B')):
    x=8+(3*j+k)*block;im.paste(figures[nm,arm][yaw].resize((block,block)),(x,y+21));draw.text((x+4,y+23),f'{arm}/{yaw}°',font=font,fill='black')
 im.save(D/'actual-technical-board.jpg',quality=93)
 print(json.dumps({k:v for k,v in out.items()if k!='states'},indent=2),flush=True)
if __name__=='__main__':main()
