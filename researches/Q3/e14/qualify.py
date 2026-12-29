from pathlib import Path
import json,hashlib,argparse
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import binary_erosion,generate_binary_structure
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;PAL=np.array([[214,39,40],[23,190,207],[44,160,44],[242,197,0],[148,103,189],[255,127,14],[31,119,180]],np.int32);GRAY=np.array([136,136,136]);S=512;N=128
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def safe_div(a,b):return float(a/b) if b else None
def parse_tile(rgb):
 X=rgb.astype(np.int32);fg=X.min(2)<230;fg[:32]=False;d=np.sqrt(((X[:,:,None,:]-PAL[None,None])**2).sum(-1));o=np.argsort(d,axis=2,kind='stable');d0=np.take_along_axis(d,o[:,:,:1],axis=2)[:,:,0];d1=np.take_along_axis(d,o[:,:,1:2],axis=2)[:,:,0];gray=(X.max(2)-X.min(2)<=38)&(X.mean(2)>=45)&fg;ok=fg&~gray&(d0<=64)&((d1-d0)>=12);label=np.where(fg,9,0).astype(np.uint8);label[gray]=8;label[ok]=(o[:,:,0][ok]+1).astype(np.uint8);return fg,label
def parse(path):
 with Image.open(path) as im:
  sz=im.size;assert abs(sz[0]/sz[1]/1.5-1)<=.03,'image aspect outside frozen 3%';img=np.array(im.convert('RGB').resize((1536,1024),Image.Resampling.LANCZOS) if sz!=(1536,1024) else im.convert('RGB'))
 fg=[];labels=[]
 for i in range(6):
  y,x=divmod(i,3);a,b=parse_tile(img[y*S:(y+1)*S,x*S:(x+1)*S]);fg.append(a);labels.append(b)
 return np.array(fg),np.array(labels),sz,img
def metrics(truth,pred,valid=None):
 if valid is None:valid=np.ones_like(truth,bool)
 C=np.zeros((10,10),np.int64);np.add.at(C,(truth[valid],pred[valid]),1)
 per=[]
 for i in range(1,9):
  n=int(C[i,:].sum());p=int(C[:,i].sum());hit=int(C[i,i]);per.append({'id':i,'true':n,'predicted':p,'match':hit,'recall':safe_div(hit,n),'precision':safe_div(hit,p),'iou':safe_div(hit,n+p-hit)})
 macro=float(np.mean([p['iou'] if p['iou'] is not None else 0 for p in per[:7]]));return {'confusion_truth_rows_pred_columns0to9':C.tolist(),'macro_target_iou':macro,'targets':per,'gray_false_colored_fraction':safe_div(C[8,1:8].sum(),C[8,:].sum())}
def projection(points,camera,n):
 ax=np.asarray(camera['axes_right_up_back']);tar=np.asarray(camera['target_m']);q=(points-tar)@ax.T;s=n/camera['picture_height_m'];return np.c_[n/2+q[:,0]*s,n/2-q[:,1]*s,q[:,2]]
def visible_points(points,cam):
 q=projection(points,cam,N);x=np.floor(q[:,0]).astype(int);y=np.floor(q[:,1]).astype(int);v=np.flatnonzero((x>=0)&(x<N)&(y>=0)&(y<N));pix=y[v]*N+x[v];o=np.lexsort((v,-q[v,2],pix));vv=v[o];pid=pix[o];first=np.r_[True,pid[1:]!=pid[:-1]];return vv[first],pid[first]
def reduce128(labels):return labels[2::4,2::4]
def held_transfer(native,actual,ai,cam):
 K=cam['grid_size'];z=(np.arange(K)+.5)/K-.5;g=np.stack(np.meshgrid(z,z,z,indexing='ij'),-1)*cam['span_m']+np.array(cam['target_m']);pts=g.reshape(-1,3);alive=np.ones(len(pts),bool)
 for m,c in zip(native,cam['train_cameras']):
  v=np.flatnonzero(alive);q=projection(pts[v],c,S);x=np.floor(q[:,0]).astype(int);y=np.floor(q[:,1]).astype(int);inside=(x>=0)&(x<S)&(y>=0)&(y<S);ok=np.zeros(len(v),bool);ok[inside]=m[y[inside],x[inside]];alive[v[~ok]]=False
 hull=alive.reshape((K,K,K));boundary=hull&~binary_erosion(hull,structure=generate_binary_structure(3,1),border_value=0);support=g[boundary];assert len(support)>0
 def transfer(labels):
  vote=np.zeros((len(support),9),np.int16)
  for i,c in enumerate(cam['train_cameras']):
   v,pix=visible_points(support,c);Y=reduce128(labels[i]).ravel()[pix];m=reduce128(native[i]).ravel()[pix];good=m&(Y>=1)&(Y<=8);np.add.at(vote,(v[good],Y[good]),1)
  cnt=vote[:,1:].sum(1);ID=np.where(cnt>0,np.argmax(vote[:,1:],axis=1)+1,9).astype(np.uint8)
  return ID,cnt
 arms={'oracle_visible_labels':transfer(actual),'ai_color_labels':transfer(ai)};res={'hull_voxel_count':int(hull.sum()),'boundary_voxel_count':len(support),'arms':{}};pred_images={}
 tr=actual # train only; held truth provided separately in caller
 for name,(labels,ct) in arms.items():
  out=[];fg=[]
  for c in cam['held_cameras']:
   v,pix=visible_points(support,c);im=np.zeros(N*N,np.uint8);im[pix]=labels[v];out.append(im.reshape(N,N));fg.append(im.reshape(N,N)>0)
  res['arms'][name]={'support_labeled':int((ct>0).sum()),'support_labeled_fraction':float(np.mean(ct>0))};pred_images[name]=np.stack(out)
 return res,pred_images

def qualify(path,out):
 assert not out.exists();out.mkdir(parents=True,mode=0o700);cam=json.loads((H/'camera.json').read_text());assert sha(H/'private'/'native-visible-truth.npz')==cam['private_truth_sha256'];truth=np.load(H/'private'/'native-visible-truth.npz',allow_pickle=False);native=truth['train'];held=truth['held'];fg,lab,sz,raw=parse(path);expected=native>0
 rows=[]
 for i,(m,a,l,t) in enumerate(zip(expected,fg,lab,native)):
  per=[]
  for j in range(1,8):
   z=t==j;n=int(z.sum());rec=safe_div(np.sum(z&(l==j)),n);per.append({'id':j,'actual_visible_pixels':n,'correct_id_recall':rec,'eligible_ge100':n>=100})
  area=float(a.mean());io=float((m&a).sum()/(m|a).sum());labelcov=float(np.isin(l,[1,2,3,4,5,6,7,8]).sum()/max(1,a.sum()));rows.append({'view':i+1,'native_ai_iou':io,'label_coverage':labelcov,'area':area,'per_target':per})
 rec=metrics(native,lab);R=rec['targets'];macro=rec['macro_target_iou'];C=np.array(rec['confusion_truth_rows_pred_columns0to9']);p,t=linear_sum_assignment(-C[1:8,1:8].T);mapped=np.copy(lab);mp={int(a+1):int(b+1) for a,b in zip(p,t)}
 for a,b in mp.items():mapped[lab==a]=b
 minimum_views=[sum(r['per_target'][i]['eligible_ge100'] and r['per_target'][i]['correct_id_recall']>=.1 for r in rows) for i in range(7)]
 gates={'all_native_ai_iou_ge85':all(r['native_ai_iou']>=.85 for r in rows),'mean_native_ai_iou_ge90':float(np.mean([r['native_ai_iou'] for r in rows]))>=.90,'all_label_coverage_ge90':all(r['label_coverage']>=.9 for r in rows),'every_target_direct_recall_ge10':all(r['recall']>=.1 for r in R[:7]),'direct_macro_iou_ge35':macro>=.35,'every_target_two_eligible_views_recall_ge10':all(x>=2 for x in minimum_views)}
 report={'schema':'animake-Q3-e14-fixed-akane-lock-color-v1','actual_image_sha256':sha(path),'actual_size':sz,'camera_sha256':sha(H/'camera.json'),'native_train_sha256':cam['native_train_sheet_sha256'],'mean_silhouette_iou':float(np.mean([r['native_ai_iou'] for r in rows])),'views':rows,'primary_direct_identity':rec,'descriptive_global_hungarian_color_to_truth':mp,'hungarian_descriptive_only':metrics(native,mapped),'target_eligible_views_with_correct_recall_ge10':minimum_views,'gates':gates,'admitted':all(gates.values())}
 np.savez_compressed(out/'fixed-parsed-labels.npz',mask=fg,labels=lab)
 if report['admitted']:
  P,pred=held_transfer(expected,native,lab,cam);ht=np.stack([reduce128(x) for x in held]);hm=ht>0
  for key,im in pred.items():
   pm=im>0;v=hm&pm;P['arms'][key].update({'held_union_silhouette_iou':float((hm&pm).sum()/(hm|pm).sum()),'held_truth_pixel_coverage':float((hm&pm).sum()/hm.sum()),'held_common_mask_metrics':metrics(ht,im,v),'held_common_labeled_fraction':float((v&(im<9)).sum()/max(1,v.sum()))})
  np.savez_compressed(out/'held-proxy-predictions.npz',**pred);P['predictions_sha256']=sha(out/'held-proxy-predictions.npz');report['held_proxy_transfer']=P
 else:report['held_proxy_transfer']='Not run: primary qualification failed; no reconstruction claim.'
 report['parsed_label_sha256']=sha(out/'fixed-parsed-labels.npz');(out/'qualification.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps({'sha':sha(out/'qualification.json'),'mean_silhouette_iou':report['mean_silhouette_iou'],'direct_macro_iou':macro,'hungarian_macro_iou':report['hungarian_descriptive_only']['macro_target_iou'],'gates':gates,'recalls':[r['recall'] for r in R[:7]],'gray_false_color':rec['gray_false_colored_fraction'],'held':report['held_proxy_transfer']},indent=2))
 # Evaluator-only actual comparison board; no use in further generation.
 pcolors=np.array([[255,255,255],*PAL.tolist(),GRAY.tolist(),[35,35,35]],np.uint8);B=Image.new('RGB',(3*256+40,8*256+4*24+38),'#f5f3ee');D=ImageDraw.Draw(B);F=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',16);D.text((10,8),'Actual native recolor: source-only input | AI | oracle truth | mismatches',font=F,fill='#263c50')
 source=np.array(Image.open(H/'native-train-sheet.png').convert('RGB'))
 # Four rows of 3×2 original views, 256px crops; use actual 512 source/AI and source score.
 for row,title in enumerate(('Actual neutral source (upper three / lower three)','Actual ImageGen result','Actual visible source IDs (truth, not input)','Direct-ID errors: red missed/wrong target, teal false target on gray')):
  y0=30+row*(2*256+24);D.text((10,y0),title,font=F,fill='#263c50')
  for i in range(6):
   y,x=divmod(i,3)
   if row==0:img=source[y*S:(y+1)*S,x*S:(x+1)*S]
   elif row==1:img=raw[y*S:(y+1)*S,x*S:(x+1)*S]
   elif row==2:img=pcolors[native[i]]
   else:
    img=np.full((S,S,3),255,np.uint8);img[native[i]>0]=[190,190,190];img[(native[i]>=1)&(native[i]<=7)&(lab[i]!=native[i])]=[225,45,54];img[(native[i]==8)&(lab[i]>=1)&(lab[i]<=7)]=[15,180,170];img[(native[i]>=1)&(native[i]<=7)&(lab[i]==native[i])]=pcolors[native[i][(native[i]>=1)&(native[i]<=7)&(lab[i]==native[i])]]
   B.paste(Image.fromarray(img).resize((256,256),Image.Resampling.LANCZOS),(10+x*260,y0+20+y*256))
 B.save(out/'actual-comparison.jpg',quality=92,optimize=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--image',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();qualify(a.image,a.out)
