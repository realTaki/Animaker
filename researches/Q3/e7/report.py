"""Prepare source-free aggregates and existing frozen-candidate screenshot comparison. No refit."""
import argparse,json,pathlib,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
import benchmark as B
def agg(f,e,c):
 a={'scope':'actual CPU geometry oracle, not a pretrained-model inference or character-art pass','prereg_sha256':B.sha(B.D/'prereg.sha256'),'candidate_freeze_sha256':e['fit_freeze_sha256'],'fit_seconds':f['seconds'],'evaluation_seconds':e['seconds'],'source_island_census':c,'official_charm_mesh_extraction':f['original_charm_extraction'],'public_rows':{},'actual_roles':{}}
 for row,ls in f['public'].items():
  o={'cards':len(ls),'angle_support':sum(x['orientation']['count']for x in ls),'axis_missing_zero_ends':sum(x['missing_zero_dir']for x in ls)}
  for arm in 'AB':
   angles=np.array(sum([x['orientation'][arm]for x in ls],[]));o[arm]={'median_deg':float(np.median(angles)),'mean_deg':float(angles.mean()),'raw_nonmanifold_edges':sum(x['arms'][arm]['upstream']['nonmanifold_edges']for x in ls),'removed_internal_cap_triangles':sum(x['arms'][arm]['removed_interior_cap_triangles']for x in ls),'corrected_nonmanifold_edges':sum(x['arms'][arm]['corrected']['nonmanifold_edges']for x in ls)}
  o['relative_median_gain']=1-o['B']['median_deg']/o['A']['median_deg'];a['public_rows'][row]=o
 for role,items in e['source_results'].items():
  z={'locks':{}}
  for key,val in items.items():
   o=f['actual'][key];rec={'actual_source_triangles':o['source_triangles'],'source_multi_run_sections':o['source_multi_run_sections'],'sequence_points':o['sequence_points'],'orientation_support':o['orientation']['count'],'orientation_median_deg':{t:float(np.median(o['orientation'][t]))for t in 'AB'},'arms':{}}
   for t in 'ABC':
    x=val[t];r={'geometry':o['arms'][t]['corrected'],'raw_upstream_nonmanifold_edges':o['arms'][t]['upstream']['nonmanifold_edges'],'sampled_rms_mm':x['sampled_symmetric_rms_mm'],'held_mean_iou':x['mean_iou'],'held_mean_depth_mae_mm':x['mean_common_depth_mae_mm'],'held':x['held']}
    r['absolute_useful_gate']=r['held_mean_iou']>=.85 and r['sampled_rms_mm']<=4 and not any(r['geometry'][q]for q in ['strict_self','nonmanifold_edges','degenerate','bad_winding'])
    rec['arms'][t]=r
   z['locks'][key]=rec
  z['summary']={}
  for t in 'ABC':
   z['summary'][t]={'mean_rms_mm':float(np.mean([i['arms'][t]['sampled_rms_mm']for i in z['locks'].values()])),'mean_iou':float(np.mean([i['arms'][t]['held_mean_iou']for i in z['locks'].values()])),'mean_common_depth_mae_mm':float(np.mean([i['arms'][t]['held_mean_depth_mae_mm']for i in z['locks'].values()])),'strict_self_total':sum(i['arms'][t]['geometry']['strict_self']for i in z['locks'].values()),'absolute_locks_pass':sum(i['arms'][t]['absolute_useful_gate']for i in z['locks'].values())}
   if t in 'AB':z['summary'][t]['pooled_median_orientation_deg']=float(np.median(sum([f['actual'][k]['orientation'][t]for k in items],[])))
  A=z['summary']['A'];C=z['summary']['B'];z['relative_orientation_gain']=1-C['pooled_median_orientation_deg']/A['pooled_median_orientation_deg'];z['relative_pass']=z['relative_orientation_gain']>=.15 and C['mean_rms_mm']<=1.1*A['mean_rms_mm'] and C['mean_iou']>=A['mean_iou']-.02
  a['actual_roles'][role]=z
 a['relative_H1a_pass']=all(z['relative_pass']for z in a['actual_roles'].values())and all(z['relative_median_gain']>=.15 for z in a['public_rows'].values());a['absolute_B_locks_pass']=sum(z['summary']['B']['absolute_locks_pass']for z in a['actual_roles'].values())
 return a
def board(src,data,W,O,path):
 # Only presentation crop changes; same frozen candidate arrays and actual raster as metric implementation.
 ww,hh=220,215;img=Image.new('RGB',(6*ww+140,6*hh+70),(247,247,246));dr=ImageDraw.Draw(img);font=ImageFont.truetype('DejaVuSans.ttf',14);bold=ImageFont.truetype('DejaVuSans-Bold.ttf',17)
 dr.text((9,8),'Real Genshin geometry • original caps and ornaments in gray; two separately edited locks in gold',font=bold,fill='#182128')
 dr.text((9,34),'Original source vs CHARM / HairDeck orientation families, identical oracle control sections. Display crop uses source bounds only.',font=font,fill='#182128')
 for ix,(role,r)in enumerate(src.items()):
  sel=r['selected'];base=[(*p,[150,153,155])for i,p in enumerate(r['parts'])if i not in sel]
  for j,angle in enumerate(B.CFG['camera_deg']):
   source=base+[(*r['parts'][i],[209,165,77])for i in sel]
   arms=[source]+[base+[(data[f'{role}-{i}{a}P'],data[f'{role}-{i}{a}F'],[209,165,77])for i in sel]for a in 'AB']
   dep,actual=B.raster(source,angle,W,O);Y,X=np.where(np.isfinite(dep));lo=[min(X),min(Y)];hi=[max(X)+1,max(Y)+1];center=(np.array(lo)+np.array(hi))/2;side=int(max(np.array(hi)-lo)+40);start=np.floor(center-side/2).astype(int);end=start+side
   for k,pp in enumerate(arms):
    _,arr=B.raster(pp,angle,W,O);m=Image.new("RGB",(side,side),(243,243,243));m.paste(Image.fromarray(arr),(int(-start[0]),int(-start[1])));m=m.resize((ww-12,ww-12));x=140+j*ww;y=70+(ix*3+k)*hh
    img.paste(m,(x+6,y))
    if j==0:dr.text((8,y+90),role+'\n'+['Source','CHARM','HairDeck'][k],font=bold,fill='#182128')
   if ix==0:dr.text((140+j*ww+55,53),f'{angle[0]}° / {angle[1]}°',font=font,fill='#182128')
 img.save(path,quality=92)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--external',type=pathlib.Path,required=True);p.add_argument('--run',type=pathlib.Path,required=True);p.add_argument('--barbara',type=pathlib.Path,required=True);p.add_argument('--lumine',type=pathlib.Path,required=True);p.add_argument('--qa',type=pathlib.Path,required=True);p.add_argument('--census',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
 B.verify_lock(a.run,a.run/'freeze.json');f=json.loads((a.run/'fit.json').read_text());e=json.loads((a.run/'evaluation.json').read_text());c=json.loads(a.census.read_text());out=agg(f,e,c);out['original_fit_sha256']=B.sha(a.run/'fit.json');out['original_evaluation_sha256']=B.sha(a.run/'evaluation.json');a.out.mkdir(exist_ok=False)
 B.init(a.external,a.qa);z=np.load(a.external/'data/head_frame_train.npz');W=float(z['W']);O=z['O'];src=B.source(a.barbara,a.lumine,W,O);data=np.load(a.run/'private-candidates.npz');board(src,data,W,O,a.out/'actual-comparison.jpg');out['figure_sha256']=B.sha(a.out/'actual-comparison.jpg');zz=np.load(a.external/'data/cards_test.npz');dd=np.load(a.external/'data/test_cards_orig_dirs.npz');hh=np.load(a.external/'data/head_frame_test.npz');out['official_data_schema']={'cards_test':{k:list(zz[k].shape)for k in zz.files},'dirs':{k:list(dd[k].shape)for k in dd.files},'head_frame_test':{k:list(hh[k].shape)for k in hh.files},'official_original_rows':int(len(dd['row_ptr'])-1),'official_original_cards':int(dd['row_ptr'][-1]),'mean_original_cards':float(dd['row_ptr'][-1]/(len(dd['row_ptr'])-1))};B.save(a.out/'aggregate.json',out)
