from pathlib import Path
import sys,json,hashlib,argparse,os,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.optimize import linear_sum_assignment
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E14_REPLAY']).resolve(strict=True);R=Path(os.environ['ANIMAKE_E14_REPORT']).resolve(strict=True);sys.path.insert(0,str(E));import qualify as base
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def audit(path,truth):
 fg,lab,sz,img=base.parse(path);m=truth>0;rows=[]
 for i,(t,f,l) in enumerate(zip(truth,fg,lab)):
  p=[]
  for j in range(1,8):
   z=t==j;n=z.sum();p.append({'id':j,'visible':int(n),'recall':base.safe_div((z&(l==j)).sum(),n),'eligible':bool(n>=100)})
  rows.append({'view':i+1,'silhouette_iou':float((m[i]&f).sum()/(m[i]|f).sum()),'palette_coverage':float(((l>=1)&(l<=8)).sum()/max(1,f.sum())),'targets':p})
 unk=base.metrics(truth[1:],lab[1:]);front=base.metrics(truth[:1],lab[:1]);C=np.asarray(unk['confusion_truth_rows_pred_columns0to9']);p,t=linear_sum_assignment(-C[1:8,1:8].T);mapping={int(a+1):int(b+1)for a,b in zip(p,t)};mapped=lab[1:].copy()
 for a,b in mapping.items():mapped[lab[1:]==a]=b
 counts=[sum(r['targets'][i]['eligible'] and r['targets'][i]['recall']>=.10 for r in rows[1:]) for i in range(7)]
 return {'image_sha256':sha(path),'size':list(sz),'five_unknown_direct':unk,'five_unknown_hungarian_diagnostic_only':base.metrics(truth[1:],mapped),'five_unknown_global_mapping_diagnostic':mapping,'five_unknown_mean_silhouette_iou':float(np.mean([x['silhouette_iou'] for x in rows[1:]])),'five_unknown_correct_eligible_view_counts':counts,'supplied_front_direct_separate':front,'supplied_front_silhouette_iou':rows[0]['silhouette_iou'],'views':rows},lab,img

def run(B,out):
 assert not out.exists();out.mkdir(mode=0o700);source=json.loads((H/'source.json').read_text());assert sha(E/'qualify.py')==source['original_qualifier_sha256'] and sha(R/'ai-color-sheet.png')==source['previous_ai_sha256']
 cams=json.loads((E/'camera.json').read_text());assert sha(E/'private/native-visible-truth.npz')==cams['private_truth_sha256'];truth=np.load(E/'private/native-visible-truth.npz',allow_pickle=False)['train'];A,al,ai=audit(R/'ai-color-sheet.png',truth);Brec,bl,bi=audit(B,truth);a=A['five_unknown_direct'];b=Brec['five_unknown_direct'];d=b['macro_target_iou']-a['macro_target_iou'];delta=[{'id':i+1,'iou_delta':y['iou']-x['iou'],'recall_delta':y['recall']-x['recall']}for i,(x,y) in enumerate(zip(a['targets'][:7],b['targets'][:7]))];leak=b['gray_false_colored_fraction']-a['gray_false_colored_fraction']
 gates={'direct_macro_gain_ge10pp':d>=.10,'at_least5_target_recalls_improved':sum(q['recall_delta']>0 for q in delta)>=5,'unknown_gray_leak_increase_le2pp':leak<=.02,'unknown_silhouette_mean_ge90_each_ge85':Brec['five_unknown_mean_silhouette_iou']>=.90 and all(v['silhouette_iou']>=.85 for v in Brec['views'][1:]),'unknown_palette_coverage_each_ge90':all(v['palette_coverage']>=.90 for v in Brec['views'][1:])};strict={'direct_macro_ge35':b['macro_target_iou']>=.35,'each_direct_recall_ge10':all(v['recall']>=.10 for v in b['targets'][:7]),'each_two_eligible_unknown_views_ge10':all(v>=2 for v in Brec['five_unknown_correct_eligible_view_counts'])};anchor={'front_macro_ge90':Brec['supplied_front_direct_separate']['macro_target_iou']>=.9,'front_silhouette_ge95':Brec['supplied_front_silhouette_iou']>=.95}
 rec={'schema':'Q3-e14-front-anchor-comparison-v1','source_sha256':sha(H/'source.json'),'A':A,'B':Brec,'five_unknown_macro_iou_delta':d,'five_unknown_gray_leak_delta':leak,'five_unknown_target_deltas':delta,'five_unknown_improvement_gates':gates,'improvement_supported':all(gates.values()),'five_unknown_strict_qualification':strict,'strict_qualified':all(strict.values()) and gates['unknown_silhouette_mean_ge90_each_ge85'] and gates['unknown_palette_coverage_each_ge90'],'front_preservation_separate':anchor,'held_or_fit':'Not part of matched follow-up.'};(out/'comparison.json').write_text(json.dumps(rec,indent=2,sort_keys=True,allow_nan=False)+'\n');np.savez_compressed(out/'parsed-labels.npz',A=al,B=bl);print(json.dumps({'result_sha256':sha(out/'comparison.json'),'A_five':a['macro_target_iou'],'B_five':b['macro_target_iou'],'gain':d,'gray_A':a['gray_false_colored_fraction'],'gray_B':b['gray_false_colored_fraction'],'A_recall':[x['recall']for x in a['targets'][:7]],'B_recall':[x['recall']for x in b['targets'][:7]],'gates':gates,'strict':strict,'front_B':Brec['supplied_front_direct_separate']['macro_target_iou'],'front_preservation':anchor},indent=2))
 # concise actual side-by-side; each row camera and source truth, A/B actual focused unknowns.
 colors=np.array([[255,255,255],*base.PAL.tolist(),base.GRAY.tolist(),[35,35,35]],np.uint8);anchor_im=np.array(Image.open(H/'native-front-anchor.png').convert('RGB'));P=240;W=4*(P+9)+10;Y=6*(P+30)+70;im=Image.new('RGB',(W,Y),'#f5f3ee');D=ImageDraw.Draw(im);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,20);sm=ImageFont.truetype(font,15);D.text((10,8),'Actual recolor comparison: only five unknown views scored',font=F,fill='#293a49')
 for j,t in enumerate(('B input (anchor only at front)','A original one-shot','B exact front anchor','Actual source truth (evaluation)')):D.text((10+j*(P+9),42),t,font=sm,fill='#293a49')
 for i in range(6):
  y,x=divmod(i,3);yy=70+i*(P+30);D.text((10,yy-3),['FRONT — supplied, not scored','+45° unknown','+90° unknown','−45° unknown','−90° unknown','180° unknown'][i],font=sm,fill='#293a49')
  for j,img in enumerate((anchor_im[y*512:(y+1)*512,x*512:(x+1)*512],ai[y*512:(y+1)*512,x*512:(x+1)*512],bi[y*512:(y+1)*512,x*512:(x+1)*512],colors[truth[i]])):im.paste(Image.fromarray(img).resize((P,P),Image.Resampling.LANCZOS),(10+j*(P+9),yy+18))
 im.save(out/'actual-anchor-comparison.jpg',quality=93,optimize=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--image',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();run(a.image,a.out)
