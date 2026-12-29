"""Source-free palette parser; known actual visible maps solely in audit."""
from pathlib import Path
import sys,json,argparse,hashlib,os
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image
H=Path(__file__).resolve().parent
E11=Path(os.environ['ANIMAKE_E11_REPLAY']);E10=Path(os.environ['ANIMAKE_E10_REPLAY'])
PAL=np.array([[214,39,40],[23,190,207],[44,160,44],[188,189,34],[148,103,189],[255,127,14],[31,119,180]],np.int32)
N=512;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def color_parse(rgb):
 fg=rgb.min(2)<230;X=rgb.astype(np.int32)
 d2=((X[:,:,None,:]-PAL[None,None])**2).sum(-1)
 order=np.argsort(d2,axis=2,kind='stable');first=np.take_along_axis(d2,order[:,:,:1],axis=2)[:,:,0];second=np.take_along_axis(d2,order[:,:,1:2],axis=2)[:,:,0]
 valid=fg&(first<=64**2)&((np.sqrt(second)-np.sqrt(first))>=12)
 label=np.where(valid,order[:,:,0]+1,0).astype(np.uint8)
 return fg,label
def parse(path):
 with Image.open(path) as im:
  original=im.size
  if abs(original[0]/original[1]/1.5-1)>.03:raise ValueError(f'aspect outside 3%: {original}')
  X=np.asarray(im.convert('RGB').resize((1536,1024),Image.Resampling.LANCZOS) if original!=(1536,1024) else im.convert('RGB'))
 f=[];l=[]
 for i in range(6):
  y,x=divmod(i,3);a,b=color_parse(X[y*N:(y+1)*N,x*N:(x+1)*N]);f.append(a);l.append(b)
 return np.asarray(f),np.asarray(l),original
def fit_labels(native,colors,mask128):
 overlap=(colors>0)&native;V=np.where(overlap,colors,0);counts=np.stack([(V==i).reshape(6,128,4,128,4).sum((2,4)) for i in range(1,8)],-1);tot=counts.sum(-1);top=counts.max(-1)
 valid=mask128&(tot>=4)&(top*2>=tot);return np.where(valid,counts.argmax(-1)+1,0).astype(np.uint8)
def qualify(path,out):
 assert not out.exists();out.mkdir(mode=0o700)
 source=np.load(E10/'paired-extraction/native.npz',allow_pickle=False);native=source['mask512'];mask128=source['mask128']
 fg,lab,size=parse(path)
 # Save raw fixed-gauge testing masks before truth audit.
 labels128=fit_labels(native,lab,mask128);np.savez_compressed(out/'ai-color-packet.npz',mask128=mask128,ai_visible_id128=labels128)
 border=np.zeros((N,N),bool);border[:2]=border[-2:]=True;border[:,:2]=border[:,-2:]=True
 rows=[]
 for i,(m,a,l) in enumerate(zip(native,fg,lab,strict=True)):
  r={'view':i+1,'native_ai_iou':float((m&a).sum()/(m|a).sum()),'area':float(a.mean()),'border':float(a[border].mean()),'palette_classified_fg':float((l>0).sum()/max(1,a.sum())),'native_foreground_labeled':float(((l>0)&m).sum()/m.sum()),'native128_labeled_fraction':float((labels128[i]>0).sum()/mask128[i].sum())}
  r['passed']=bool(r['native_ai_iou']>=.85 and .03<=r['area']<=.75 and r['border']<=.02 and r['palette_classified_fg']>=.90 and r['native_foreground_labeled']>=.90);rows.append(r)
 # Evaluator-only true source labels, no use in generated packet.
 true=np.stack([np.load(E11/'private_eval'/f'train-truth-{i}-visible-label.npy',allow_pickle=False) for i in range(1,7)])
 assert np.array_equal(true>0,native)
 C=np.zeros((7,7),np.int64);valid=(lab>0)&(true>0);np.add.at(C,(lab[valid]-1,true[valid]-1),1)
 a,b=linear_sum_assignment(-C);mapping={int(x+1):int(y+1) for x,y in zip(a,b,strict=True)}
 aligned=np.zeros_like(lab)
 for x,y in mapping.items():aligned[lab==x]=y
 per=[];color_gates=[]
 for i in range(1,8):
  m=true==i;pr=aligned==i;v=int((m&pr).sum());cnt=int(m.sum());un=int((m|pr).sum());dominant=[]
  for j in range(6):
   if m[j].sum()>=100:
    z=np.bincount(lab[j][m[j]],minlength=8);winner=int(np.argmax(z[1:])+1)
    dominant.append({'view':j+1,'dominant_ai_color':winner,'share_of_true_visible':float(z[winner]/m[j].sum()),'global_match':mapping[winner]==i})
  per.append(dict(source_id=i,source_visible_pixels=cnt,assigned_color=next(k for k,v in mapping.items() if v==i),iou=v/un if un else None,recall=v/cnt if cnt else None,dominant_per_view=dominant))
 for i in range(1,8):
  counts=[int((x==i).sum()) for x in labels128];color_gates.append(dict(color=i,counts128=counts,qualified=sum(counts)>=16 and sum(v>0 for v in counts)>=2))
 macro=float(np.mean([x['iou'] for x in per]));mean=float(np.mean([x['native_ai_iou'] for x in rows]))
 gates={'all_views_admitted':all(r['passed'] for r in rows),'mean_native_ai_iou_ge_0_90':mean>=.90,'all_seven_colors_min_supply':all(x['qualified'] for x in color_gates),'macro_oracle_match_ge_0_35':macro>=.35,'each_source_recall_ge_0_10':all(x['recall']>=.10 for x in per)}
 rec={'schema':'animake-Q3-e12-color-qualification-v1','source_sheet_sha256':sha(path),'raw_size':list(size),'palette_rgb':PAL.tolist(),'mean_native_ai_iou':mean,'views':rows,'global_train_color_to_source_mapping':mapping,'raw_color_source_intersections':C.tolist(),'oracle_macro_iou':macro,'oracle_per_source':per,'color_supply':color_gates,'gates':gates,'admitted_before_proxy_coverage':all(gates.values()),'packet_sha256':sha(out/'ai-color-packet.npz')}
 (out/'qualification.json').write_text(json.dumps(rec,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print(json.dumps(rec,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();qualify(a.image,a.out)
