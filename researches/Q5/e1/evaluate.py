"""Evaluate actual coherent held source after fit freeze; source-free metrics and genuine figure."""
import argparse,json,time,pathlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_dilation
from fit import C,W,sha,write,centroid,box,fullmask,load_context,raster
def side_decision(obs,side,cam,aware):
 ct=centroid(obs);y=np.radians(cam['yaw_deg']);cos=np.cos(y)
 if ct is None or obs.sum()<C['min_visible_pixels']:
  return 'conflict_missing' if cos>=C['front_absence_cos_min'] else 'abstain'
 if aware and abs(cos)<.2:return 'abstain'
 expect=side*np.sign(cos) if aware else side
 if abs(ct[0]-W/2)<2.:return 'abstain'
 return 'conflict_side' if (ct[0]-W/2)*expect<0 else 'consistent_visible'
def decision(obs,expected,strict,possible):
 n=obs.sum();p=expected.sum();mx=possible.sum();mn=strict.sum()
 if n<C['min_visible_pixels']:
  if mn>=C['missing_certain_pixels']:return 'conflict_missing'
  return 'consistent_hidden' if mx<C['min_visible_pixels']else 'abstain'
 if mx<C['min_visible_pixels'] or p<C['min_visible_pixels']:return 'abstain'
 b=box(expected);allowed=max(C['conflict_centroid_min_px'],np.linalg.norm((b[2:]-b[:2])/2))
 dist=np.linalg.norm(centroid(obs)-centroid(expected));dil=binary_dilation(possible,iterations=C['possible_dilation_px'])
 if (obs&dil).any() or dist<=allowed:return 'consistent_visible'
 return 'conflict_localization'
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepared',type=pathlib.Path,required=True);p.add_argument('--candidate',type=pathlib.Path,required=True);p.add_argument('--held',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 lock=json.loads((a.candidate/'freeze.json').read_text());assert all(sha(a.candidate/k)==v for k,v in lock['files'].items())
 rec=json.loads((a.held/'receipt.json').read_text());assert rec['candidate_freeze_sha256']==sha(a.candidate/'freeze.json')
 can=json.loads((a.candidate/'candidates.json').read_text());assert can['prepared_receipt_sha256']==sha(a.prepared/'receipt.json')
 co=load_context(a.prepared/'coarse-context.npz');assert sha(a.prepared/'coarse-context.npz')==can['context_sha256']
 candidates=can['rows'];rows=[];tiles=[];start=time.perf_counter()
 assert [[v['camera']['yaw_deg'],v['camera']['elevation_deg']]for v in rec['views']]==C['held_yaw_elevation']
 for v in rec['views']:
  c=v['camera'];lr=a.held/v['label_path'];ir=a.held/v['rgb_path'];assert sha(lr)==v['label_sha'] and sha(ir)==v['rgb_sha'];lab=np.asarray(Image.open(lr));rgb=np.array(Image.open(ir));d,_,ctx=raster(co,c);over=rgb.copy();proxy=ctx.copy()
  for name,id in C['target_semantics'].items():
   r=candidates[name];obs=lab==id;x=r['x'];m=fullmask(x,c,d);S=fullmask(x,c,d,-C['depth_margin_m']);P=fullmask(x,c,d,C['depth_margin_m'])
   assert (S<=m).all() and (m<=P).all()
   isect=int((obs&m).sum());union=int((obs|m).sum());center=float(np.linalg.norm(centroid(obs)-centroid(m))) if obs.any() and m.any()else None
   decs={'A0':side_decision(obs,r['front_side'],c,False),'A1':side_decision(obs,r['front_side'],c,True),'B':decision(obs,m,S,P)}
   rows.append(dict(cue=name,yaw=c['yaw_deg'],elevation=c['elevation_deg'],observed_pixels=int(obs.sum()),predicted_pixels=int(m.sum()),strict_pixels=int(S.sum()),possible_pixels=int(P.sum()),iou=isect/union if union else None,centroid_px=center,decisions=decs))
   # Red actual contour, cyan projected contour on original true matte render.
   edge=lambda x:x&~__import__('scipy').ndimage.binary_erosion(x)
   over[edge(obs)]=[255,92,60];over[edge(m)]=[58,240,255]
   proxy[m]=[81,145,120] if name=='iris'else [132,98,158]if name=='ornament'else [35,43,58]
  tiles.append((c,rgb,proxy,over))
 summary={}
 for method in ['A0','A1','B']:
  ls=[r['decisions'][method]for r in rows];bad=sum(x.startswith('conflict')for x in ls);absn=ls.count('abstain');n=len(ls)
  summary[method]={'false_conflicts':bad,'abstain':absn,'correct_decisions':n-bad-absn,'false_conflict_rate_all':bad/n,'false_conflict_rate_decided':bad/(n-absn)if n>absn else None,'coverage':(n-absn)/n}
 visible=[r for r in rows if r['observed_pixels']>=C['min_visible_pixels']];pred=[r for r in rows if r['predicted_pixels']>=C['min_visible_pixels']];both=[r for r in visible if r['predicted_pixels']>=C['min_visible_pixels']];common=[r['centroid_px']for r in both]
 rel=summary['B']['false_conflicts']<=summary['A1']['false_conflicts']*(1-C['relative_false_conflict_reduction']) if summary['A1']['false_conflicts']else summary['B']['false_conflicts']==0
 scores={'true_visible':len(visible),'predicted_visible':len(pred),'both_visible':len(both),'recall':len(both)/len(visible),'precision':len(both)/len(pred)if pred else None,'union_mean_iou':float(np.mean([r['iou']for r in rows if r['iou']is not None])),'visible_source_mean_iou':float(np.mean([r['iou']for r in visible])),'common_median_centroid_px':float(np.median(common))if common else None}
 gates={'B_absolute_false_conflict':summary['B']['false_conflict_rate_all']<=C['absolute_false_conflict_max'],'B_relative_vs_A1':rel,'B_coverage':summary['B']['coverage']>=C['coverage_min'],'B_localization':bool(common)and scores['common_median_centroid_px']<=C['reprojection_centroid_gate_px']}
 a.out.mkdir();im=Image.new('RGB',(5*228,2*690+64),(246,247,249));draw=ImageDraw.Draw(im);font=ImageFont.truetype('DejaVuSans.ttf',13);bold=ImageFont.truetype('DejaVuSans-Bold.ttf',16)
 draw.text((8,6),'Actual fixed model: source (top), coarse context + cue proxy (middle), actual and projected contour (bottom)',font=bold,fill='#18212b');draw.text((8,29),'Red=true visible cue, cyan=coarse prediction; held cameras drawn once after fit freeze. No actual texture or target geometry fitted.',font=font,fill='#18212b')
 for i,(c,rgb,proxy,over)in enumerate(tiles):
  X=(i%5)*228;Y=54+(i//5)*690
  draw.text((X+4,Y),f"{c['yaw_deg']:+}° / {c['elevation_deg']:+}°",font=font,fill='#18212b')
  for k,t in enumerate([rgb,proxy,over]):
   z=Image.fromarray(t).resize((220,220));im.paste(z,(X+4,Y+20+k*221))
 im.save(a.out/'actual-held-comparison.jpg',quality=91)
 result={'scope':'30 genuine coherent cue-view negatives on one actual model; no positive sensitivity estimate','candidate_freeze_sha256':sha(a.candidate/'freeze.json'),'held_receipt_sha256':sha(a.held/'receipt.json'),'rows':rows,'summary':summary,'localization':scores,'gates':gates,'overall':all(gates.values()),'figure_sha256':sha(a.out/'actual-held-comparison.jpg'),'seconds':time.perf_counter()-start}
 write(a.out/'result.json',result);print(json.dumps({k:result[k]for k in ['summary','localization','gates','overall']},indent=2))
if __name__=='__main__':main()
