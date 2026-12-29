"""Independent actual native A/B geometry, physical source-relative IDs and held key/midpoint checks."""
import sys,json,hashlib,time,collections
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from constants import *
from dq_native import Wrist,held,PosedGLB
from posed_glb import join
from strict_crossing_gate import exact,cross_exact
sys.path.insert(0,'${ANIMAKE_RASTER_BUILD_ROOT}')
from render import render
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
norm=lambda x:np.linalg.norm(x,axis=-1)
def geometric_area(X,F):return np.cross(X[F[:,1]]-X[F[:,0]],X[F[:,2]]-X[F[:,0]])
def material(X,r):
 e=np.array(r['actual_loop_edge_ids']);t=np.array(r['edge_barycentric_t']);v=X[e[:,0]]*(1-t[:,None])+X[e[:,1]]*t[:,None];area=norm(np.cross(v,np.roll(v,-1,axis=0)).sum(0))*.5;per=norm(np.roll(v,-1,axis=0)-v).sum();_,s,_=np.linalg.svd(v-v.mean(0),full_matrices=False)
 return {'area_mm2':float(area*1e6),'ratio_bind':float(area*1e6/r['area_mm2']),'perimeter_mm':float(per*1000),'plane_RMS_mm':float(s[-1]/np.sqrt(len(v))*1000)}
def actual_pairs(parts,ix,G,sel):
 x=parts[NAME].points;X=x[ix];f=parts[NAME].triangles;selfp=exact(X,G,sel);out={'self':set(map(tuple,selfp.tolist()))}
 T=x[f[sel]];lo,hi=T.min((0,1)),T.max((0,1))
 for n,z in parts.items():
  if n==NAME:continue
  tt=z.points[z.triangles];b=((tt.max(1)>=lo)&(tt.min(1)<=hi)).all(1)
  if not b.any():continue
  a=((x[f].max(1)>=tt[b].min((0,1)))&(x[f].min(1)<=tt[b].max((0,1)))).all(1)&sel
  if not a.any():continue
  pairs=cross_exact(x,f,z.points,z.triangles,selected_a=a,selected_b=b)
  if len(pairs):out[n]=set(map(tuple,pairs.tolist()))
 return out
def counts(a):return {n:len(v)for n,v in sorted(a.items())if v}
def identity(a):return {n:sorted([list(q)for q in v])for n,v in sorted(a.items())if v}
def total(a):return sum(len(v)for v in a.values())
def delta(a,b):return {n:v-a.get(n,set())for n,v in b.items()if v-a.get(n,set())}
def scene_crop(parts,center,B,sel):
 P,F,O=join(list(parts.values()));i=list(parts).index(NAME);rows=np.flatnonzero(O==i);assert len(rows)==len(sel);O[:]=0;O[rows[sel]]=1
 P=(P-center)@B
 out={}
 for yaw in (0,90):
  _,clay,wire,own=render(P,F,yaw,0,.19,480,O)
  for name,img in [('clay',clay),('wire',wire)]:
   col=np.repeat(img[:,:,None],3,axis=2).astype(float);mask=own==1;col[mask]=.45*col[mask]+.55*np.array([75,172,197]);out[yaw,name]=Image.fromarray(np.uint8(col))
 return out
def main():
 start=time.time();limit=float((D/'evaluation-start.unix').read_text())+600
 a=PosedGLB(SOURCE);b=PosedGLB(D/'private-B.glb');w=Wrist(a);wB=Wrist(b);Q=w.P;F=w.F;_,ix,inv=np.unique(np.round(Q,7),axis=0,return_index=True,return_inverse=True);G=inv[F];sel=w.sel[F].any(1);assert int(sel.sum())==927
 selected=G[sel];edges=np.unique(np.sort(selected[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0);P0=Q[ix];ar0=norm(geometric_area(P0,selected));er0=norm(P0[edges[:,0]]-P0[edges[:,1]])
 assert np.min(ar0)>1e-15 and np.min(er0)>1e-12,'source degenerate selected support'
 loop0=json.loads((D/'private-material-loops.json').read_text());loops=[r for r in loop0['actual_weight_level_loops']if r['qualified']];assert [r['level']for r in loops]==LEVELS
 fixed=held(a);states=[]
 for c,rs in fixed.items():
  for q in rs:
   states.extend([(c,q['time'],'held',q['frame60']),(c,q['midpoint'],'midpoint',q['frame60'])])
  states.extend([(c,0.,'control-start',None),(c,a.clip_length(c),'control-end',None)])
 states.extend([(None,0.,'control-bind',None),('Idle_Loop',a.clip_length('Idle_Loop')*.5,'unrelated',None),('Walk_Loop',a.clip_length('Walk_Loop')*.5,'unrelated',None),('Guard',.1,'development',6)])
 results=[];ids=[];images={};errors={'keys':[],'midpoints':[]};areas={'A':[], 'B':[]};edgestrain={'A':[],'B':[]};firat=[];dots=[];motionmax=0.;sourceexact=0.;dupeA=0.;dupeB=0.;maxother=0.
 for c,t,kind,fr in states:
  if time.time()>limit:raise SystemExit('STOP physical eval combined wall cap')
  pa={q.name:q for q in a.parts(clip=c,time=t)};pb={q.name:q for q in b.parts(clip=c,time=t)};assert len(pa)==len(pb)==34 and list(pa)==list(pb)
  for n,q in pa.items():
   z=pb[n];assert np.array_equal(q.triangles,z.triangles)
   if n!=NAME:assert np.array_equal(q.points,z.points)
  X=pa[NAME].points;Y=pb[NAME].points;assert np.array_equal(X[~w.sel],Y[~w.sel]);maxother=max(maxother,float(norm(X[~w.sel]-Y[~w.sel]).max())*1000)
  if c in CLIPS:
   target,_,_=w.direct(c,t);err=float(norm(Y[w.ids]-target).max())*1000
   if kind=='midpoint':errors['midpoints'].append(err)
   elif kind=='held' or kind.startswith('control'):errors['keys'].append(err)
  else:
   err=0.;assert np.array_equal(X,Y)
  gapA=float(norm(X[w.sel]-X[ix[inv[w.sel]]]).max())*1000;gapB=float(norm(Y[w.sel]-Y[ix[inv[w.sel]]]).max())*1000;dupeA=max(dupeA,gapA);dupeB=max(dupeB,gapB)
  XA=X[ix];XB=Y[ix];qa=actual_pairs(pa,ix,G,sel);qb=actual_pairs(pb,ix,G,sel);new=delta(qa,qb);aarea=[material(XA,l)for l in loops];barea=[material(XB,l)for l in loops]
  ea=abs(norm(XA[edges[:,0]]-XA[edges[:,1]])/er0-1);eb=abs(norm(XB[edges[:,0]]-XB[edges[:,1]])/er0-1);fa=geometric_area(XA,selected);fb=geometric_area(XB,selected);ra=norm(fa)/ar0;rb=norm(fb)/ar0;dt=np.sum(fa*fb,axis=1)/np.maximum(norm(fa)*norm(fb),1e-30)
  mm=float(norm(X[w.sel]-Y[w.sel]).max())*1000;motionmax=max(motionmax,mm)
  if kind=='held':
   areas['A'].extend([abs(z['ratio_bind']-1)for z in aarea]);areas['B'].extend([abs(z['ratio_bind']-1)for z in barea]);edgestrain['A'].extend(ea);edgestrain['B'].extend(eb);firat.extend(rb);dots.extend(dt)
  row={'clip':c,'time':t,'phase':kind,'frame60':fr,'actual_analytic_DQ_readback_mm':err,'actual_world_B_vs_A_max_mm':mm,'native_duplicate_A_B_max_mm':[gapA,gapB],'source_section_areas_A':aarea,'B_section_areas':barea,'actual_edge_strain_A_p95_max':[float(np.percentile(ea,95)),float(ea.max())],'actual_edge_strain_B_p95_max':[float(np.percentile(eb,95)),float(eb.max())],'actual_area_min_ratio_A_B':[float(ra.min()),float(rb.min())],'actual_facet_dot_min':float(dt.min()),'actual_A_counts':counts(qa),'actual_B_counts':counts(qb),'actual_new_counts':counts(new),'A_total':total(qa),'B_total':total(qb),'novel_total':total(new)}
  results.append(row);ids.append({'clip':c,'time':t,'phase':kind,'A_exact_pairs':identity(qa),'B_exact_pairs':identity(qb),'new_exact_pairs':identity(new)})
  if (c,kind,fr)in [('Guard','held',7),('Run_Guard','held',6),('Guard','held',35)]:
   center,B=w.camera(c,t);images[c,fr,'A']=scene_crop(pa,center,B,sel);images[c,fr,'B']=scene_crop(pb,center,B,sel)
  print(c,round(t,4),kind,'actual area ratios A/B',[round(z['ratio_bind'],3)for z in aarea],[round(z['ratio_bind'],3)for z in barea],'strict',total(qa),total(qb),total(new),'DQread_mm',err,'sec',time.time()-start,flush=True)
  (D/'evaluation-progress.json').write_text(json.dumps(results,indent=2)+'\n')
 h=[r for r in results if r['phase']=='held'];assert len(h)==13
 A=np.array(areas['A']).reshape(-1,2);B=np.array(areas['B']).reshape(-1,2);aerr=np.median(A);berr=np.median(B);Aedge=np.array(edgestrain['A']);Bedge=np.array(edgestrain['B']);ep=[np.percentile(Aedge,95),np.percentile(Bedge,95)];em=[Aedge.max(),Bedge.max()]
 g={'G1_native_exact':max(errors['keys'])<=.05 and dupeB<=.01 and dupeB<=dupeA+.01 and maxother==0,'G2_material_area':berr<=.5*aerr and B.mean()<=.15 and (B.mean(0)<=A.mean(0)+.02).all(),'G3_actual_strain_area_orientation':ep[1]<=ep[0]+.03 and em[1]<=em[0]+.05 and min(firat)>=.25 and min(dots)>0,'G4_no_new_physical':all(r['novel_total']==0 and r['B_total']<=r['A_total']for r in results),'G5_local_design_bound':motionmax<=8 and maxother==0,'G6_native_interpolation':max(errors['midpoints'])<=.15}
 out={'source_sha256':SOURCE_SHA,'B_sha256':sha(D/'private-B.glb'),'held_count':len(h),'controls_and_midpoints_count':len(results)-len(h),'actual_all_owners':34,'actual_selected_original_T':int(sel.sum()),'actual_selected_unique_edges':len(edges),'section_material_abs_error_A_B_median':[float(aerr),float(berr)],'section_material_abs_error_A_B_mean':[float(A.mean()),float(B.mean())],'each_level_abs_area_error_A_mean':A.mean(0).tolist(),'each_level_abs_area_error_B_mean':B.mean(0).tolist(),'actual_edge_strain_p95_A_B':list(map(float,ep)),'actual_edge_strain_max_A_B':list(map(float,em)),'B_held_selected_face_area_ratio_min':float(min(firat)),'B_vs_A_held_facet_dot_min':float(min(dots)),'fresh_held_actual_A_B_pairs':[sum(r['A_total']for r in h),sum(r['B_total']for r in h)],'fresh_held_novel_pairs':sum(r['novel_total']for r in h),'all_state_novel_pairs':sum(r['novel_total']for r in results),'max_analytic_key_readback_mm':max(errors['keys']),'max_analytic_midpoint_readback_mm':max(errors['midpoints']),'max_B_vs_A_mm':motionmax,'max_unaffected_mm':maxother,'physical_duplicate_A_B_max_mm':[dupeA,dupeB],'gates_without_stock':{k:bool(v)for k,v in g.items()},'elapsed_s':time.time()-start,'actual_rows':results}
 (D/'evaluation-result.json').write_text(json.dumps(out,indent=2)+'\n');(D/'actual-pair-identities.json').write_text(json.dumps(ids,indent=2)+'\n')
 # Presentation only actual technical owner highlight, both fixed source-anchored views.
 size=250;board=Image.new('RGB',(4*size+100,3*(size+45)+75),'white');dr=ImageDraw.Draw(board);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';f=ImageFont.truetype(font,16);title=ImageFont.truetype(font,23)
 dr.text((12,9),'Actual wrist technical views | A original LBS / B local DQS',font=title,fill='black');dr.text((12,39),'Blue = same actual selected original wrist faces, complete native body/cloth context',font=f,fill='black')
 for row,(c,fr)in enumerate((('Guard',7),('Run_Guard',6),('Guard',35))):
  y=75+row*(size+45);dr.text((9,y),f'{c}, frame60={fr} | same source-anchored local camera',font=f,fill='black')
  for j,yaw in enumerate((0,90)):
   for k,arm in enumerate(('A','B')):
    i=2*j+k;x=20+i*size;im=images[c,fr,arm][yaw,'clay'];board.paste(im.resize((size,size)),(x,y+21));dr.text((x+5,y+22),f'{arm} / {yaw}°',font=f,fill='black')
 board.save(D/'actual-technical-board.jpg',quality=94)
 print(json.dumps({k:v for k,v in out.items()if k!='actual_rows'},indent=2),flush=True)
if __name__=='__main__':main()
