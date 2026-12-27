"""Source-dark/model-skin gap directions using actual prior physical hair
ID render, not assumed source-strand correspondence. Fit a small fixed
anatomical movement on observed fit yaw angles only; holdouts remain separate.
ID colors are actual rendered physical solid names, not an image generated
by another model. This is a bounded candidate-direction diagnostic."""
import argparse,json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
p=argparse.ArgumentParser();p.add_argument('calibration',type=Path);p.add_argument('prior_render',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
C=json.loads(a.calibration.read_text());pal=json.loads((a.prior_render/'palette.json').read_text());rgb=np.array([q['rgb'] for q in pal]);targets=['principal sweep','slim returning fork','splayed far fringe','last right narrow wisp','right long lock','right temple feather'];IDs=[next(i for i,q in enumerate(pal) if q['name']==n) for n in targets]
rows=[]
for q in C['fit']+C['holdout']:
 n=q['frame'];R,A,I=[np.array(Image.open(a.prior_render/f'{k}-{n}.png').convert('RGB')).astype(int)[175:295,100:420] for k in ('raw','model','id')]
 r,g,b=R.transpose(2,0,1);dark=(R.max(2)<155)&(R.min(2)>18)&(r-g<36)&(b-g>-17);source_skin=(r-g>12)&(r-b>19)&(r>150)
 r,g,b=A.transpose(2,0,1);skin=(r-g>12)&(r-b>19)&(r>150);m=dark&skin
 labels=np.full(m.shape,-1)
 for i,v in enumerate(rgb):labels[np.all(I==v,axis=2)]=i
 _,ni=distance_transform_edt(labels<0,return_indices=True);near=labels[ni[0],ni[1]];_,ni2=distance_transform_edt(~dark,return_indices=True);yy,xx=np.indices(m.shape)
 row={'frame':n,'split':q['split'],'yaw_deg':q['yaw_deg'],'source_dark_model_skin_pixels':int(m.sum()),'parts':{}}
 for i in IDs:
  miss=m&(near==i);over=(labels==i)&source_skin;row['parts'][pal[i]['name']]={'missing_pixels':int(miss.sum()),'nearest_id_to_missing_dxdy':np.median(np.c_[xx[miss]-ni[1][miss],yy[miss]-ni[0][miss]],axis=0).tolist() if miss.any() else None,'false_cover_pixels':int(over.sum()),'false_cover_to_source_dark_dxdy':np.median(np.c_[ni2[1][over]-xx[over],ni2[0][over]-yy[over]],axis=0).tolist() if over.any() else None}
 rows.append(row)
fit={}
for n in targets:
 v=[q for q in rows if q['split']=='fit' and q['parts'][n]['missing_pixels']>30]
 if len(v)<3:continue
 t=np.deg2rad([q['yaw_deg'] for q in v]);u=np.array([q['parts'][n]['nearest_id_to_missing_dxdy'] for q in v]);X=np.c_[np.cos(t),-np.sin(t)]
 dx,dz=np.linalg.lstsq(X,u[:,0]*1.65/520,rcond=None)[0];dy=-np.median(u[:,1])*1.65/520
 fit[n]={'fit_views':len(v),'fixed_approx_delta_H':[float(dx),float(dy),float(dz)]}
out={'scope':'nearest actual visible physical ID to source-dark/model-skin mismatch in fixed x100..419 y175..294 crop, proxy direction only; observed camera yaw selected on fit >30 such pixels; source/body shape, occlusion and ID ambiguity limit metric; no reverse view inferred','fit':fit,'frames':rows}
a.out.write_text(json.dumps(out,indent=2));print(json.dumps(fit,indent=2))
