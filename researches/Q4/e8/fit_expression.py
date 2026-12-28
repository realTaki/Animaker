"""Cached genuine GLR → custom fixed-camera inverse GNM → exact official mapper.
No GMR; no held control labels/masks read."""
from native_glb import SHA,GLB
from render_actual import Camera,CFG,ROOT
import argparse,json,time,resource
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from gnm.shape import gnm_numpy,gnm_landmarks
from ai_edge_litert.interpreter import Interpreter
def png(p):return np.asarray(Image.open(p).convert('RGB'))
class Estimator:
 def __init__(self,a):
  for p,k in [(a.glr,'glr_sha256'),(a.glr_metadata,'glr_metadata_sha256'),(a.shape,'shape_sha256'),(a.mapper,'mapper_sha256'),(a.mapper_metadata,'mapper_metadata_sha256'),(a.identity,'identity_source_sha256')]:assert SHA(p)==CFG[k],k
  self.model=gnm_numpy.GNM.from_custom_file(a.shape);self.identity=np.load(a.identity)['identity'].reshape(253)
  V,S=self.model.vertices_and_landmarks(gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68,identity=self.identity);self.axis=np.sign([S[45,0]-S[36,0],S[27,1]-S[8,1],S[30,2]-.5*(S[0,2]+S[16,2])]);assert np.array_equal(self.axis,[1,1,1])
  B=np.asarray(self.model.expression_basis);names=np.asarray(self.model.expression_names).astype(str)
  x=np.zeros(383,np.float32);x[0]=.4;x[90]=-.2;assert np.max(abs(self.model(identity=self.identity,expression=x)-(V+np.tensordot(x,B,axes=1))))<2e-6
  M=json.loads(a.mapper_metadata.read_text());assert M['input_expression_names']==names.tolist() and M['input_dimension']==383 and M['output_dimension']==68;self.out_names=M['output_expression_names']
  GL=json.loads(a.glr_metadata.read_text())['signatures'][0]['tasks'][0]['landmarks'];self.ids=np.asarray(GL['landmark_indices'][:663],int)
  self.V=V[self.ids].astype(float)*self.axis;self.B=B[:,self.ids].astype(float)*self.axis;self.eye_z=float(S[36:48,2].mean())
  e=(self.B**2).sum((0,2));self.stable=np.argsort(e,kind='stable')[:int(len(e)*CFG['gnm']['stable_fraction'])]
  self.eyeIds={}
  for side,pre in [('L','left_eye_region_'),('R','right_eye_region_')]:
   sel=np.array([s.startswith(pre)for s in names]);energy=(self.B[sel]**2).sum((0,2));thisx=(self.V[:,0]*energy).sum()/energy.sum();assert (thisx>0)==(side=='L')
   self.eyeIds[side]=np.argsort(-energy,kind='stable')[:max(1,int(len(energy)*CFG['gnm']['nearest_eye_energy_fraction']))]
  st=time.perf_counter();self.glr=Interpreter(model_path=str(a.glr),num_threads=CFG['threads']);self.glr.allocate_tensors();self.sig=self.glr.get_signature_runner('serving_default');self.map=Interpreter(model_path=str(a.mapper),num_threads=CFG['threads']);self.map.allocate_tensors();self.mi=self.map.get_input_details()[0]['index'];self.mo=self.map.get_output_details()[0]['index'];self.cold=time.perf_counter()-st
 def predict_glr(self,image):
  assert image.shape==(448,448,3);st=time.perf_counter();z=self.sig(image=np.asarray(image,np.uint8)[None]);dt=time.perf_counter()-st
  q=np.asarray(z['landmarks_pixel'][0],float);s=np.sqrt(np.maximum(np.asarray(z['landmarks_variances'][0,:,0],float),0));assert q.shape==(729,2)and s.shape==(729,)and np.isfinite(q).all()and np.isfinite(s).all()
  return q,s,dt
 def camera(self,q,s,cam):
  ids=self.stable;v=self.V[ids];d=np.zeros((len(ids),2,3));d[:,0,0]=v[:,0];d[:,1,0]=-v[:,1];d[:,0,1]=1;d[:,1,2]=1
  wt=1/np.clip(s[ids],CFG['gnm']['sigma_floor_px'],CFG['gnm']['sigma_cap_px']);aa=(d*wt[:,None,None]).reshape(-1,3);bb=(q[ids]*wt[:,None]).reshape(-1)
  c=np.linalg.lstsq(aa,bb,rcond=None)[0];assert np.isfinite(c).all()and c[0]>0
  sm=c[0]/cam['pixels_per_m'];offset=np.array(cam['center_m'],float);offset[0]+=(c[1]-224)/cam['pixels_per_m'];offset[1]-=(c[2]-224)/cam['pixels_per_m'];offset[2]=np.mean([cam['eye_centroids_m'][s][2]for s in ['L','R']])-sm*self.eye_z
  geom={'scale_m_per_gnm':float(sm),'offset_m':offset.tolist(),'frontal_pixel_scale':float(c[0]),'frontal_pixel_translation':c[1:].tolist(),'stable_landmarks':len(ids),'stable_indices_sha256':__import__('hashlib').sha256(ids.astype('<i4').tobytes()).hexdigest(),'axis':self.axis.tolist(),'eye_depth_gauge':'actual neutral native optic midpoint, front calibration oracle'}
  return geom
 def expression(self,q,s,cam,geo,yaw):
  t=time.perf_counter();sm=geo['scale_m_per_gnm'];o=np.array(geo['offset_m']);X=self.V*sm+o;R=Rotation.from_euler('y',yaw,degrees=True).as_matrix();v=X@R.T;scale=cam['pixels_per_m'];center=np.array(cam['center_m'])
  p=(v[:,:2]-center[:2])*[scale,-scale]+224;D=(self.B*sm)@R.T;D=D[:,:,:2]*[scale,-scale];M=D.transpose(1,2,0).reshape(-1,383)
  wt=np.repeat(1/np.clip(s[:663],CFG['gnm']['sigma_floor_px'],CFG['gnm']['sigma_cap_px']),2);A=M*wt[:,None];b=(q[:663]-p).ravel()*wt
  lam=CFG['gnm']['ridge_px'];C=A.T@A;C.flat[::384]+=lam*lam;coef=np.clip(np.linalg.solve(C,A.T@b),-CFG['gnm']['score_coefficient_clip'],CFG['gnm']['score_coefficient_clip']).astype(np.float32)
  pred=p+np.einsum('e,evi->vi',coef,D);self.map.set_tensor(self.mi,coef.reshape(1,383));tmap=time.perf_counter();self.map.invoke();mapms=(time.perf_counter()-tmap)*1000;out=self.map.get_tensor(self.mo).ravel();assert np.isfinite(out).all()
  ch={x:float(np.clip(out[self.out_names.index('eyes_closed_'+x.lower())],0,1))for x in ['L','R']}
  return ch,coef,out,{'fit_landmark_mae_px':float(np.linalg.norm(pred-q[:663],axis=1).mean()),'coeff_rms':float(np.sqrt(np.mean(coef**2))),'eye_sigma_median':{x:float(np.median(s[self.eyeIds[x]]))for x in ['L','R']},'fit_and_map_seconds':time.perf_counter()-t,'mapper_ms':mapms}
def palette(rgb,id,box,node):
 x,y,X,Y=box;rr=rgb[y:Y,x:X];m=id[y:Y,x:X]==node+1;step=CFG['baseline']['palette_bin_step'];q=np.minimum(255,(rr.astype(int)//step)*step+step//2)
 pos=np.unique(q[m],axis=0);neg=np.unique(q[~m],axis=0);assert len(pos)>0 and len(neg)>0
 return {'positive':pos.tolist(),'negative':neg.tolist()}
def rgb_mask(rgb,box,pal):
 x,y,X,Y=map(int,box);im=rgb[y:Y,x:X];p,n=np.asarray(pal['positive']),np.asarray(pal['negative']);flat=im.reshape(-1,3);dp=cKDTree(p).query(flat)[0];dn=cKDTree(n).query(flat)[0];m=(dp<=CFG['baseline']['rgb_nearest_positive_distance_max'])&(dp+CFG['baseline']['rgb_nearest_margin']<dn)
 out=np.zeros(rgb.shape[:2],bool);out[y:Y,x:X]=m.reshape(im.shape[:2]);return out
def height(m):
 y=np.where(m)[0]
 if len(y)==0:return 0.
 lo,hi=np.quantile(y,CFG['baseline']['height_quantile']);return float(hi-lo+1)
def far(side,yaw,cam):return abs(yaw)>CFG['visibility']['far_eye_abstain_abs_yaw_gt_deg']and np.sign(yaw)==np.sign(cam['eye_centroids_m'][side][0])
def main():
 ap=argparse.ArgumentParser()
 for n in ['asset','glr','glr-metadata','shape','mapper','mapper-metadata','identity','calibration','out']:ap.add_argument('--'+n,type=Path,required=True)
 ap.add_argument('--observations',type=Path);ap.add_argument('--calibration-freeze',type=Path);a=ap.parse_args();assert SHA(a.asset)==CFG['source_sha256'];a.out.mkdir(exist_ok=False);E=Estimator(a);t=time.perf_counter()
 if a.observations is None:
  r=json.loads((a.calibration/'receipt.json').read_text());cam=r['camera'];G=GLB(a.asset);C=Camera(G,CFG);assert C.to_json()==cam
  frames={}
  for row in r['rows']:
   p=a.calibration/row['image'];assert SHA(p)==row['image_sha256'];f=a.calibration/row['id_file'];assert SHA(f)==row['id_sha256'];frames[row['label']]=(png(p),np.load(f)['id'])
  rgb,id=frames['neutral'];q,s,sec=E.predict_glr(rgb);geo=E.camera(q,s,cam);neutral,coef,out,meta=E.expression(q,s,cam,geo,0)
  aperture={}
  for side in ['L','R']:
   box=C.box(side,0,CFG['baseline']['roi_pad_px']);pal=palette(rgb,id,box,CFG['optics'][side]);o=height(rgb_mask(rgb,box,pal));c=height(rgb_mask(frames[side+'closed'][0],box,pal));aperture[side]={'palette':pal,'box':box,'open_height':o,'closed_height':c,'valid':bool(o>c+0.5),'open_true_pixels':int((id==CFG['optics'][side]+1).sum()),'closed_true_pixels':int((frames[side+'closed'][1]==CFG['optics'][side]+1).sum())}
  np.savez_compressed(a.out/'private-front-expression.npz',q=q,sigma=s,coefficient=coef,official_68=out)
  z={'source_sha256':SHA(a.asset),'calibration_receipt_sha256':SHA(a.calibration/'receipt.json'),'camera':cam,'gnm_geometry':geo,'front_raw_neutral':neutral,'front_neutral_fit':meta,'aperture_calibration':aperture,'weights':{k:CFG[k]for k in CFG if k.endswith('_sha256')},'cold_load_seconds':E.cold,'front_GLR_seconds':sec,'private_front_expression_sha256':SHA(a.out/'private-front-expression.npz'),'calibration_source_scope':'actual FRONT only, no held observations'}
  (a.out/'freeze.json').write_text(json.dumps(z,indent=2)+'\n');print('actual frontal freeze',neutral,{k:{a:v[a]for a in ['open_height','closed_height','valid']}for k,v in aperture.items()},geo,flush=True)
 else:
  fr=json.loads(a.calibration_freeze.read_text());obs=json.loads((a.observations/'receipt.json').read_text());assert obs['calibration_freeze_sha256']==SHA(a.calibration_freeze)and obs['source_sha256']==fr['source_sha256']==CFG['source_sha256'];cam=obs['camera'];assert cam==fr['camera']
  cache={};out=[];private=[];last={}
  for row in obs['rows']:
   path=a.observations/row['image'];assert SHA(path)==row['image_sha256'];h=row['image_sha256'];rgb=png(path)
   if h not in cache:cache[h]=E.predict_glr(rgb)
   q,s,glr_sec=cache[h];raw,coeff,oo,met=E.expression(q,s,cam,fr['gnm_geometry'],row['yaw']);private.append((q,s,coeff,oo))
   vals={a:{s:None for s in ['L','R']}for a in ['A','B','C']};conf={};ap={}
   for side in ['L','R']:
    isfar=far(side,row['yaw'],cam);sg=met['eye_sigma_median'][side];apc=fr['aperture_calibration'][side];h1=height(rgb_mask(rgb,row['roi'][side],apc['palette']));ap[side]=h1
    conf[side]={'common_far_eye_abstain':bool(isfar),'glr_sigma_px':sg,'gnm_abstain':bool(isfar or sg>CFG['gnm']['eye_sigma_median_max_px']),'aperture_abstain':bool(isfar or not apc['valid'])}
    if not conf[side]['gnm_abstain']:
     vals['A'][side]=raw[side];base=fr['front_raw_neutral'][side];vals['B'][side]=float(np.clip((raw[side]-base)/max(1e-6,1-base),0,1))
    if not conf[side]['aperture_abstain']:vals['C'][side]=float(np.clip((apc['open_height']-h1)/(apc['open_height']-apc['closed_height']),0,1))
   if row['frame']==0:last={a:{s:0. for s in ['L','R']}for a in vals}
   for arm in vals:
    for side in vals[arm]:
     if vals[arm][side]is not None:last[arm][side]=vals[arm][side]
   out.append({**{k:row[k]for k in ['id','sequence','frame','yaw','image_sha256']},'controls':vals,'export_controls':{a:d.copy()for a,d in last.items()},'confidence':conf,'aperture_height_px':ap,'raw_mapper_blink':raw,'gnm':met,'actual_glr_inference_seconds':glr_sec})
  np.savez_compressed(a.out/'private-predicted-model-output.npz',q=np.stack([v[0]for v in private]),sigma=np.stack([v[1]for v in private]),coefficients=np.stack([v[2]for v in private]),openxr=np.stack([v[3]for v in private]))
  z={'source_sha256':SHA(a.asset),'calibration_freeze_sha256':SHA(a.calibration_freeze),'observations_sha256':SHA(a.observations/'receipt.json'),'rows':out,'actual_unique_GLR_RGB_inputs':len(cache),'unique_glr_total_seconds':sum(v[2]for v in cache.values()),'overall_seconds':time.perf_counter()-t,'private_predictions_sha256':SHA(a.out/'private-predicted-model-output.npz'),'scope':'no held closure/ID/pose fitting truth read; only fixed known-pose observations'}
  (a.out/'freeze.json').write_text(json.dumps(z,indent=2)+'\n');print('actual held frozen',len(out),'unique',len(cache),'seconds',z['overall_seconds'],flush=True)
if __name__=='__main__':main()
