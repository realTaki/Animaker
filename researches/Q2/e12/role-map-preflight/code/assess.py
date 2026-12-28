"""Actual role normal/depth reliability diagnostics; no reconstruction or 3D truth."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import label,binary_closing,binary_fill_holes,distance_transform_edt,gaussian_filter,affine_transform,binary_dilation
from scipy.optimize import least_squares
from scipy.stats import spearmanr
W=384
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def finite(x):
 x=float(x);return x if np.isfinite(x) else None
def canvas(im):
 im=im.convert('RGB');im.thumbnail((W,W),Image.Resampling.LANCZOS);o=Image.new('RGB',(W,W));o.paste(im,((W-im.width)//2,(W-im.height)//2));return np.asarray(o)
def component(a):
 m=binary_closing(a,np.ones((3,3),bool));L,n=label(m,np.ones((3,3),bool));c=np.bincount(L.ravel());c[0]=0
 if c.max()==0:raise ValueError('empty observation mask')
 m=L==c.argmax();return binary_fill_holes(m)
def skin(rgb):
 r,g,b=rgb.astype(float).transpose(2,0,1);m=(r>125)&(r-g>7)&(r-b>12)&(g>65);return m,component(m)
def mapmask(rgb,kind):
 return component(rgb.max(2)>24 if kind=='normal' else rgb.mean(2)>12)
def region(m):
 y,x=np.where(m);top=int(y.min());rows=np.arange(top,min(W,top+int(.35*W)))
 widths=[np.ptp(np.flatnonzero(m[j]))+1 for j in rows if m[j].any()];w=float(max(widths));y0=np.arange(top+6,min(W,top+round(.42*w)+1));return top,w,y0
def boundaries(m):
 Y=np.flatnonzero(m.any(1));l=np.array([np.flatnonzero(m[j]).min() for j in Y],float);r=np.array([np.flatnonzero(m[j]).max()+1 for j in Y],float);return Y,l,r
def sim(source,m):
 st,sw,y=region(source);mt,mw,_=region(m);sy,l,r=boundaries(source);my,ml,mr=boundaries(m)
 sc=np.clip(sw/mw,.65,1.55);sx=np.interp(st+.25*sw,sy,(l+r)/2);mx=np.interp(mt+.25*mw,my,(ml+mr)/2);x0=np.clip(sx-sc*mx,-115,115);y0=np.clip(st-sc*mt,-115,115)
 target=np.c_[np.interp(y,sy,l),np.interp(y,sy,r)]
 def fun(p):
  s,dx,dy=p;k=(y-dy)/s
  pp=s*np.c_[np.interp(k,my,ml),np.interp(k,my,mr)]+dx
  # One fixed crown anchor weighted sqrt(number of sampled rows).
  return np.r_[(pp-target).ravel(),(s*mt+dy-st)*np.sqrt(len(y))]
 q=least_squares(fun,[sc,x0,y0],bounds=([.65,-115,-115],[1.55,115,115]),loss='soft_l1',f_scale=3,max_nfev=150)
 s,dx,dy=q.x
 return q.x,{'scale':float(s),'dx_px':float(dx),'dy_px':float(dy),'upper_boundary_fit_mae_px':float(np.mean(np.abs(fun(q.x)[:-1]))),'source_upper_skull_width_px':sw,'shift_pct_skull_width':[float(dx/sw*100),float(dy/sw*100)],'top_source_px':st,'top_raw_map_px':mt,'fitted_upper_rows':len(y)}
def warp(arr,T,order=1):
 s,dx,dy=T;offset=[-dy/s,-dx/s]
 if arr.ndim==2:return affine_transform(arr,np.eye(2)/s,offset=offset,output_shape=(W,W),order=order,mode='constant',cval=0,prefilter=False)
 return np.stack([warp(arr[:,:,i],T,order) for i in range(arr.shape[2])],axis=-1)
def iou(a,b):
 z=(a|b).sum();return float((a&b).sum()/z) if z else None
def contour_regions(s,m,a,chin):
 top,sw,y=region(s);Y=np.arange(W)[:,None];cut=int(y[-1])+1;reg1=(Y<cut);reg2=(Y>=cut)&(Y<=chin);reg3=Y<=chin
 return {'upper_raw':iou(s&reg1,m&reg1),'upper_aligned':iou(s&reg1,a&reg1),'lower_raw':iou(s&reg2,m&reg2),'lower_aligned':iou(s&reg2,a&reg2),'through_chin_raw':iou(s&reg3,m&reg3),'through_chin_aligned':iou(s&reg3,a&reg3),'split_row':cut,'chin_row':chin}
def normalized(a):
 n=np.linalg.norm(a,axis=-1);return a/np.maximum(n[...,None],1e-12),n
def corr(a,b):
 return finite(np.corrcoef(a,b)[0,1]) if len(a)>2 and np.std(a)>1e-12 and np.std(b)>1e-12 else None
def stats(gd,gn,m):
 d=gd[m];n=gn[m];dd=np.linalg.norm(d,axis=1);nn=np.linalg.norm(n,axis=1);ok=(dd>=.0005)&(nn>=.05);v=d[ok];w=n[ok];den=(v*v).sum()
 if not len(v):return {'pixels':int(len(d)),'direction_pixels':0},(v,w)
 cos=np.clip(np.einsum('ij,ij->i',v,w)/(dd[ok]*nn[ok]),-1,1);dot=(v*w).sum()
 e={'pixels':int(len(d)),'direction_pixels':int(len(v)),'direction_mean_cosine':float(cos.mean()),'direction_median_angle_deg':float(np.median(np.degrees(np.arccos(cos)))),'positive_direction_fraction':float((cos>0).mean()),'pearson_xy':[corr(v[:,i],w[:,i]) for i in range(2)],'spearman_xy':[finite(spearmanr(v[:,i],w[:,i]).statistic) if len(v)>2 and np.std(v[:,i])>1e-12 and np.std(w[:,i])>1e-12 else None for i in range(2)],'unconstrained_slope_normal_per_depth_gradient':float(dot/den),'slope_positive':bool(dot>0)}
 return e,(v,w)
def raw_stats(im,kind):
 rgb=np.array(im.convert('RGB'));m=mapmask(rgb,kind);inside=distance_transform_edt(m)>=4
 if kind=='normal':
  n=rgb/127.5-1;L=np.linalg.norm(n,axis=2)[inside];z=n[:,:,2][inside]
  return dict(native_pixels=int(inside.sum()),unit_075_125_fraction=float(((L>=.75)&(L<=1.25)).mean()),unit_090_110_fraction=float(((L>=.90)&(L<=1.10)).mean()),norm_median=float(np.median(L)),norm_p05_p95=np.quantile(L,[.05,.95]).tolist(),positive_z_fraction=float((z>0).mean()))
 d=rgb.mean(2)[inside]/255;spread=rgb.max(2)[inside].astype(int)-rgb.min(2)[inside].astype(int)
 return dict(native_pixels=int(inside.sum()),gray_channel_maxspread_2_fraction=float((spread<=2).mean()),range_p01_p99=np.quantile(d,[.01,.99]).tolist(),near_white_fraction=float((d>=.98).mean()),far_black_fraction=float((d<=.03).mean()))
def patch(d,mask,pt):
 x,y=pt;z=d[y-3:y+4,x-3:x+4];m=mask[y-3:y+4,x-3:x+4]
 if z.shape!=(7,7) or m.sum()<35:return None
 return float(np.median(z[m]))
def ordering(d,m,obs):
 p=patch(d,m,obs['nose']);c=[patch(d,m,x) for x in obs['cheeks']];out={'nose':p,'cheeks':c,'nose_minus_cheek':None if p is None or any(x is None for x in c) else p-float(np.mean(c))}
 if 'forehead'in obs:
  k=[patch(d,m,x)for x in obs['forehead']];out['forehead_samples_center_left_right']=k;out['forehead_center_minus_lateral']=None if any(x is None for x in k) else k[0]-(k[1]+k[2])/2
 return out
def split_panel(im,i):
 return im.crop((i*im.width//3,0,(i+1)*im.width//3,im.height))
def edge_mask(a):
 from scipy.ndimage import binary_erosion
 return a&~binary_erosion(a,np.ones((3,3),bool))
def overlay(rgb,source,normal,depth,chin):
 out=rgb.copy();Y=np.arange(W)[:,None];use=Y<=chin
 # source white / normal cyan / depth orange, with overlap green white.
 s=edge_mask(source)&use;n=edge_mask(normal)&use;d=edge_mask(depth)&use
 out[s]=[255,255,255];out[n]=[0,220,255];out[d]=[255,152,12];out[n&d]=[55,250,130];return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--external',type=Path,required=True,help='JSON role -> exact source-crop paths in provenance order');p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 provenance=a.repo/'tasks/geometry-guidance-provenance.json';prov=json.loads(provenance.read_text());ext=json.loads(a.external.read_text());annp=Path(__file__).with_name('source-annotations.json');obs=json.loads(annp.read_text());R={};fig=[];all_grads={}
 for role in ['pilot','manju','willow']:
  d=a.repo/'tasks'/role/'inputs/views/head-bald';spec=prov['roles'][role];df=d/'depth-map-three-view.png';drow=next(x for x in spec['outputs']if x['kind']=='depth');assert sha(df)==drow['sha256'];depthsheet=Image.open(df)
  Nrows=[x for x in spec['outputs']if x['kind']=='normal'];R[role]={'source_video_sha256':spec.get('source_video_sha256'),'views':[]};all_grads[role]=[]
  for i,row in enumerate(spec['source_frames']):
   src=Path(ext[role][i]);assert sha(src)==row['sha256'];S=canvas(Image.open(src));rawskin,sm=skin(S)
   if role=='manju':nf=d/f"normal-map-f{row['frame']:03d}.png";ns=next(x for x in Nrows if x['frame']==row['frame']);assert sha(nf)==ns['sha256'];Npic=Image.open(nf)
   else:nf=d/'normal-map-three-view.png';ns=Nrows[0];assert sha(nf)==ns['sha256'];Npic=split_panel(Image.open(nf),i)
   Dpic=split_panel(depthsheet,i);rawN=raw_stats(Npic,'normal');rawD=raw_stats(Dpic,'depth')
   Nc=canvas(Npic);Dc=canvas(Dpic);nm=mapmask(Nc,'normal');dm=mapmask(Dc,'depth');tn,nfit=sim(sm,nm);td,dfit=sim(sm,dm)
   nm1=warp(nm.astype(np.uint8),tn,0)>0;dm1=warp(dm.astype(np.uint8),td,0)>0;ni=np.clip(warp(Nc.astype(float),tn),0,255);di=np.clip(warp(Dc.astype(float),td),0,255);Nv,L=normalized(ni/127.5-1);depth=di.mean(2)/255
   o=obs[role][i];chin=o['chin'];nei=contour_regions(sm,nm,nm1,chin);dei=contour_regions(sm,dm,dm1,chin)
   Y=np.arange(W)[:,None];base=(Y<=chin)&(distance_transform_edt(sm)>=4)&(distance_transform_edt(nm1)>=4)&(distance_transform_edt(dm1)>=4)&(L>=.75)&(L<=1.25)&(Nv[:,:,2]>=.30)
   E=np.zeros((W,W),bool)
   for x0,y0,x1,y1 in o['eyes']:E[y0:y1,x0:x1]=True
   E=binary_dilation(E,iterations=4)
   smoothmask=base&~E&(distance_transform_edt(rawskin)>=3);optic=base&E
   # Smooth the observed depth within its own foreground, not over background;
   # compare physical gradient in source pixel coordinates to decoded normal slope.
   den=gaussian_filter(dm1.astype(float),2,mode='constant');dd=gaussian_filter(depth*dm1,2,mode='constant')/np.maximum(den,1e-12);dy,dx=np.gradient(dd);gd=np.stack([dx,dy],axis=-1);gn=np.stack([-Nv[:,:,0],Nv[:,:,1]],axis=-1)/np.maximum(Nv[:,:,2,None],1e-12)
   g,vg=stats(gd,gn,smoothmask);og,ovg=stats(gd,gn,optic);upper,_=stats(gd,gn,smoothmask&(Y<nei['split_row']));lower,_=stats(gd,gn,smoothmask&(Y>=nei['split_row']));all_grads[role].append((vg,ovg))
   rec={'frame':row['frame'],'estimated_yaw_deg':row['yaw_deg'],'source_sha256':row['sha256'],'normal_image_sha256':ns['sha256'],'depth_image_sha256':drow['sha256'],'normal_panel_size':list(Npic.size),'depth_panel_size':list(Dpic.size),'normal_raw':rawN,'depth_raw':rawD,'registration_normal':nfit,'registration_depth':dfit,'contour_normal':nei,'contour_depth':dei,'upper_normal_depth_iou':iou(nm1&(Y<nei['split_row']),dm1&(Y<nei['split_row'])),'lower_normal_depth_iou':iou(nm1&(Y>=nei['split_row'])&(Y<=chin),dm1&(Y>=nei['split_row'])&(Y<=chin)),'both_registration_gate':bool(nei['upper_aligned']>=.90 and nei['lower_aligned']>=.85 and dei['upper_aligned']>=.90 and dei['lower_aligned']>=.85),'smooth':g,'smooth_upper_skull':upper,'smooth_lower_skin':lower,'eye_region':og,'ordering':ordering(depth,base,o)}
   R[role]['views'].append(rec);fig.append((role,i,S,np.uint8(ni),np.uint8(di),overlay(S,sm,nm1,dm1,chin),rec));print(role,i,'reg',nei['upper_aligned'],nei['lower_aligned'],dei['upper_aligned'],dei['lower_aligned'],'normal-depth',g.get('direction_median_angle_deg'),og.get('direction_median_angle_deg'),flush=True)
  vv=np.concatenate([x[0][0]for x in all_grads[role]]);ww=np.concatenate([x[0][1]for x in all_grads[role]]);slope=float((vv*ww).sum()/np.sum(vv*vv))
  R[role]['pooled_positive_depth_gauge']={'slope_unconstrained':slope,'positive':slope>0,'pixels':len(vv),'note':'same scalar for three distinct view candidates, arbitrary intensity gauge; not metric depth'}
  if slope>0:
   for r,(sm,op) in zip(R[role]['views'],all_grads[role]):
    for key,(x,y) in [('smooth',sm),('eye_region',op)]:
     r[key]['normalized_RMS_using_one_role_scale']=float(np.sqrt(np.sum((slope*x-y)**2)/np.maximum(np.sum(y*y),1e-12))) if len(x) else None
 save(a.output/'result.json',{'scope':'Actual source-registered independently generated maps, no metric 3D truth; positive slope is a consistency diagnostic','provenance_sha256':sha(provenance),'protocol_sha256':sha(Path(__file__).with_name('protocol.md')),'source_annotations_sha256':sha(annp),'source_code_sha256':sha(__file__),'roles':R})
 # Single readable figure for all9 view examples, each with actual aligned source and cue maps/overlay.
 font='/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'
 if not Path(font).exists():font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
 F=lambda n:ImageFont.truetype(font,n);cw=208;ch=208;left=122;H=105+3*3*(ch+17)+58;ww=left+4*cw+270
 im=Image.new('RGB',(ww,H),'#f5f7fa');draw=ImageDraw.Draw(im)
 draw.text((16,10),'Q2/e12 | Actual three-role geometry-guide preflight',font=F(29),fill='#122333');draw.text((16,49),'Source + independently generated normal/depth (similarity only, no mesh truth)',font=F(19),fill='#344759')
 for j,x in enumerate(['Source RGB','Aligned normal','Aligned depth','Silhouette overlay']):draw.text((left+j*cw+5,82),x,font=F(18),fill='#152a38')
 for j,(role,i,S,N,D,O,r) in enumerate(fig):
  y=105+j*(ch+17);draw.text((8,y+10),role.capitalize(),font=F(18),fill='#183242');draw.text((8,y+35),f"{r['estimated_yaw_deg']:+.0f}°",font=F(18),fill='#183242')
  for k,x in enumerate([S,N,D,O]):im.paste(Image.fromarray(x).resize((cw,ch),Image.Resampling.LANCZOS),(left+k*cw,y))
  x=left+4*cw+9;n=r['contour_normal'];d=r['contour_depth'];g=r['smooth'];e=r['eye_region'];s=r['registration_normal'];t=r['registration_depth']
  rows=[f"Skull IoU  N {n['upper_aligned']:.3f} / D {d['upper_aligned']:.3f}",f"Lower IoU N {n['lower_aligned']:.3f} / D {d['lower_aligned']:.3f}",f"Scale N {s['scale']:.2f} / D {t['scale']:.2f}",f"Smooth angle {g.get('direction_median_angle_deg',float('nan')):.1f}°",f"Eye angle {e.get('direction_median_angle_deg',float('nan')):.1f}°",f"Smooth +dir {100*g.get('positive_direction_fraction',0):.0f}%",f"Raw norm ±10% {100*r['normal_raw']['unit_090_110_fraction']:.0f}%"]
  for i,l in enumerate(rows):draw.text((x,y+15+i*26),l,font=F(16),fill='#26394a')
 draw.text((17,H-34),'Overlay: white source  ·  cyan normal  ·  orange depth  ·  green N/D overlap. Angles compare predicted gradients, not source 3D.',font=F(18),fill='#344759')
 im.save(a.output/'actual-role-map-comparison.jpg',quality=92,subsampling=0)
if __name__=='__main__':main()
