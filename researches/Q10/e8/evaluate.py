"""Source-truth evaluator; runs after exact held predictions and withheld-light rendering freeze."""
from pathlib import Path
import sys,json,hashlib,time
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from PIL import Image,ImageDraw,ImageFont
from common import S,Y,LIGHT,CHECK,angle,toRGB
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(x):
 x=np.asarray(x);return {'n':int(x.size),'mean':float(x.mean()),'p95':float(np.percentile(x,95)),'median':float(np.median(x))}if x.size else {'n':0,'mean':None,'p95':None,'median':None}
def auc(p,n):
 p=np.asarray(p);n=np.asarray(n)
 if not len(p)or not len(n):return None
 r=rankdata(np.r_[p,n]);return float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n)))
def empty():return defaultdict(list)
def add(store,kind,mass,label,AA,BB,valid):
 for key in [f'{kind}-all',f'{kind}-{mass}']:
  store[key].append((label.copy(),AA.copy(),BB.copy(),valid.copy()))
def collapse(z):
 if not z:return None
 q,A,B,V=[np.concatenate(a)for a in zip(*z)];s=q==1;p=q==0
 nS,nP=int(s.sum()),int(p.sum());sv=s&V;pv=p&V
 rate=lambda x,y:float(x.sum()/y.sum())if y.sum()else None
 ta=rate(s&(A>=.15),s);fa=rate(p&(A>=.15),p);tb=rate(s&V&(B>=15),s);fb=rate(p&(~V|(B>=15)),p)
 return {'true_geometry_or_shade_only_pairs':nS,'true_pigment_only_pairs':nP,'B_shape_coverage':rate(sv,s),'B_pigment_coverage':rate(pv,p),'A_geometry_or_shade_recall':ta,'A_pigment_FPR':fa,'B_conservative_geometry_or_shade_recall':tb,'B_conservative_pigment_FPR':fb,'A_balanced_accuracy':(ta+1-fa)/2 if ta is not None and fa is not None else None,'B_conservative_balanced_accuracy':(tb+1-fb)/2 if tb is not None and fb is not None else None,'common_valid_pair':{'shape_count':int(sv.sum()),'pigment_count':int(pv.sum()),'A_shape_recall':rate(sv&(A>=.15),sv),'A_pigment_FPR':rate(pv&(A>=.15),pv),'B_shape_recall':rate(sv&(B>=15),sv),'B_pigment_FPR':rate(pv&(B>=15),pv),'A_AUC':auc(A[sv],A[pv]),'B_AUC':auc(B[sv],B[pv])}}
def main():
 st=time.monotonic();obs=D/'observed/held';pred=D/'predictions/held';truth=D/'evaluator-private/held';receipt=json.load(open(pred/'receipt.json'));cap=json.load(open(obs/'receipt.json'));assert len(receipt['views'])==4 and len(cap['views'])==4
 store=defaultdict(list);per=[];normall=[];normalgeom=[];alball=[];withheldall=[];boards=[];norig=ngood=0
 for k,r in enumerate(receipt['views']):
  for j,hh in enumerate(r['B_check_prediction_sha256']):assert sha(pred/f'v{k}-pred-check{j}.png')==hh
  path=pred/f'v{k}-inference.npz';assert sha(path)==r['A_B_predictor_sha256'];a=np.load(path);x=np.load(truth/f'v{k}-native.npz')
  target=x['target'];m=target>0;assert np.array_equal(target,a['target']);valid=a['B_valid'];assert np.all(~valid|m)
  N=x['nativeN'];G=x['geometricN'];P=x['nativeP'];F=x['face'];al=x['albedo'];B=a['B_normals'];A=a['A_luminance'];arc=x['faces'];adj=x['adj']
  normalerr=angle(B[valid],N[valid]);ngerr=angle(B[valid],G[valid]);alerr=np.abs(a['B_albedo'][valid]-al[valid]).mean(1);normall.extend(normalerr);normalgeom.extend(ngerr);alball.extend(alerr)
  nr=int(m.sum());nv=int(valid.sum());norig+=nr;ngood+=nv;actual=[]
  for j in range(2):
   o=np.asarray(Image.open(truth/f'v{k}-withheld-light{j}.png'),float);z=np.asarray(Image.open(pred/f'v{k}-pred-check{j}.png'),float);err=np.abs(o[valid]-z[valid]).mean(1);actual.extend(err);withheldall.extend(err)
  colors=toRGB(al).astype(float)@Y
  local=defaultdict(list);ambiguity={str(i):{'eligible_actual_adjacent_depth_pairs':0,'geometric_non_class_pairs':0,'shading_non_class_pairs':0,'all_original_visible_same_mass_pairs':0,'excluded_nonadjacent_or_discontinuous':0}for i in (3,4)}
  boardtruth=np.zeros((S,S),'u1');boardA=np.zeros((S,S),'u1');boardB=np.zeros((S,S),'u1')
  for dy,dx in [(0,3),(3,0)]:
   s1=(slice(0,S-dy),slice(0,S-dx));s2=(slice(dy,S),slice(dx,S));q1=target[s1];q2=target[s2];same=(q1>0)&(q1==q2);fa,fb=F[s1].astype('i8'),F[s2].astype('i8');key=np.minimum(fa,fb)*int(arc)+np.maximum(fa,fb);eligible=same&((fa==fb)|np.isin(key,adj))&(np.linalg.norm(P[s1]-P[s2],axis=-1)<=5*float(x['world_pixel_m']))
   ga=angle(G[s1],G[s2]);na=angle(N[s1],N[s2]);lum=np.abs(colors[s1]-colors[s2]);valid2=valid[s1]&valid[s2]
   A0=np.max(np.abs(A[s1]-A[s2])/np.maximum(A[s1]+A[s2],.02),axis=-1);B0=angle(B[s1],B[s2])
   for mass in (3,4):
    old=same&(q1==mass);sub=eligible&(q1==mass);ss=ambiguity[str(mass)];ss['all_original_visible_same_mass_pairs']+=int(old.sum());ss['eligible_actual_adjacent_depth_pairs']+=int(sub.sum());ss['excluded_nonadjacent_or_discontinuous']+=int((old&~sub).sum())
    for kind,theta in [('geom',ga),('shade',na)]:
     shape=sub&(theta>=18)&(lum<=4);pig=sub&(theta<=4)&(lum>=12);sel=shape|pig;lab=shape[sel].astype('u1');ss[('geometric_'if kind=='geom'else'shading_')+'non_class_pairs']+=int((sub&~sel).sum())
     add(store,kind,mass,lab,A0[sel],B0[sel],valid2[sel]);add(local,kind,mass,lab,A0[sel],B0[sel],valid2[sel])
     if kind=='geom':
      bt=boardtruth[s1];ba=boardA[s1];bb=boardB[s1];bt[pig]=2;bt[shape]=1;ba[shape&(A0>=.15)]=1;ba[pig&(A0>=.15)]=2;bb[shape&valid2&(B0>=15)]=1;bb[pig&valid2&(B0>=15)]=2;bb[sel&~valid2]=3
  per.append({'index':k,'yaw_pitch':cap['views'][k]['yaw_pitch'],'original_target_visible_px':nr,'B_valid_pixels':nv,'B_pixel_coverage':nv/nr,'source_class_ambiguity':ambiguity,'classification':{z:collapse(y)for z,y in local.items()},'actual_native_shading_normal_error_deg':stats(normalerr),'actual_geo_face_normal_error_deg':stats(ngerr),'actual_intrinsic_albedo_linear_MAE':stats(alerr),'withheld_lit_RGB_MAE':stats(actual)})
  # Actual board: source unlit, actual controlled light, truth geometry-only and pigment-only, A/B actual detected edges. No fake highlights/geometry.
  orig=np.asarray(Image.open(truth/f'v{k}-actual-native-unlit.png')).copy();matte=np.asarray(Image.open(truth/f'v{k}-clay.png')).copy();inimg=np.asarray(Image.open(obs/f'v{k}-light1.png')).copy();im0=matte.copy();im1=matte.copy();im2=matte.copy()
  for img,code in [(im0,boardtruth),(im1,boardA),(im2,boardB)]:
   img[code==1]=[55,205,225];img[code==2]=[245,82,137];img[code==3]=[241,197,61]
  boards.append((orig,inimg,im0,im1,im2))
 agg={k:collapse(v)for k,v in store.items()};g=agg['geom-all'];qual=json.load(open(D/'qualification.json'));assert qual['passed']
 coverage=ngood/norig;norm=stats(normall);ng=stats(normalgeom);alb=stats(alball);wh=stats(withheldall)
 denominator=all(agg[f'geom-{i}']['true_geometry_or_shade_only_pairs']>=50 and agg[f'geom-{i}']['true_pigment_only_pairs']>=50 for i in [3,4]) and g['true_geometry_or_shade_only_pairs']>=500 and g['true_pigment_only_pairs']>=500
 gates={'truth_denominators':denominator,'geometry_recall':g['B_conservative_geometry_or_shade_recall']>=.65 and g['B_conservative_geometry_or_shade_recall']>=g['A_geometry_or_shade_recall']-.05,'pigment_false_positives':g['B_conservative_pigment_FPR']<=.25 and g['B_conservative_pigment_FPR']<=g['A_pigment_FPR']-.20,'balanced_accuracy':g['B_conservative_balanced_accuracy']>=.75 and g['B_conservative_balanced_accuracy']>=g['A_balanced_accuracy']+.10,'both_classes_and_masses_valid_pair_coverage':all(agg[k]['B_shape_coverage']>=.75 and agg[k]['B_pigment_coverage']>=.75 for k in ['geom-all','geom-3','geom-4']),'authored_shading_normal_accuracy':norm['mean']<=6,'withheld_light_accuracy_and_coverage':wh['mean']<=4 and coverage>=.75}
 result={'question':'Q10/e8 controlled actual native unknown albedo vs geometric face relief','source_sha256':cap['source_sha256'],'source_actual_target_masses':[3,4],'same_7_input_light_images_A_B':True,'source_ordinary_material_unlit':True,'qualification':qual,'views':per,'aggregate':agg,'actual_B_pixel_coverage':coverage,'actual_shading_normal_error_deg':norm,'actual_B_vs_geometric_normal_error_deg':ng,'actual_albedo_linear_MAE':alb,'actual_withheld_light_RGB_MAE':wh,'gates':{k:bool(v)for k,v in gates.items()},'passed':all(gates.values()),'capture_seconds_held':cap['capture_seconds'],'image_only_inference_seconds_held':receipt['actual_image_only_seconds'],'evaluation_seconds':time.monotonic()-st,'geometry_fit_executed':False}
 def js0(v):return int(v)if isinstance(v,np.integer)else float(v)if isinstance(v,np.floating)else bool(v)if isinstance(v,np.bool_)else str(v)
 (D/'result.json').write_text(json.dumps(result,indent=2,default=js0))
 bsize=350;board=Image.new('RGB',(5*bsize,2*bsize+105),(244,241,236));dr=ImageDraw.Draw(board);ft=lambda x:ImageFont.load_default(size=x);dr.text((8,7),'Actual native Akane: unknown pigment and physical relief are distinct',fill='#223849',font=ft(28));dr.text((8,44),'Cyan = actual geom-only / detected correct; pink = true pigment-only / falsely called geometry; yellow = abstain',fill='#223849',font=ft(17));headers=['Original UV (unlit)','Actual relit RGB','Native true edge classes','A image contrast','B inferred normal']
 for i,z in enumerate(headers):dr.text((i*bsize+6,82),z,fill='#223849',font=ft(17))
 for j,k in enumerate([0,2]):
  for i,im in enumerate(boards[k]):board.paste(Image.fromarray(im).resize((bsize,bsize)),(i*bsize,105+j*bsize))
 board.save(D/'actual-held-edge-board.jpg',quality=90)
 print(json.dumps({'aggregate':agg,'actual_B_pixel_coverage':coverage,'shading_normal':norm,'geometric_normal':ng,'withheld_light':wh,'gates':gates},indent=2,default=js0))
if __name__=='__main__':main()
