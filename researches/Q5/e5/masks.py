"""Frozen Q5/e5 nominal-grid chroma/containment diagnostics (no semantic truth)."""
from pathlib import Path
import hashlib,json,argparse,math
import numpy as np
from PIL import Image
from scipy.ndimage import label
SCHEMA=['FLAT FACE','FRONT GUIDE','SIDE GUIDE','VISIBLE EYE','COMPLETE EYE','SCLERA','IRIS','PUPIL','HIGHLIGHTS','LID','LASH','BROW']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cells(rgb):
 H,W=rgb.shape[:2]
 for i,name in enumerate(SCHEMA):
  x0=(i%4)*W//4;x1=(i%4+1)*W//4;y0=(i//4)*H//3;y1=(i//4+1)*H//3;cw=x1-x0;ch=y1-y0;px=math.ceil(.02*cw);py=math.ceil(.02*ch)
  crops=[x0+px,y0+math.ceil(.12*ch)+py,x1-px,y1-py];x,y,X,Y=crops;im=rgb[y:Y,x:X,:3].astype(np.int16);r,g,b=im.transpose(2,0,1);green=(g>145)&(g-r>40)&(g-b>35);z,n=label(~green);counts=np.bincount(z.ravel());keep=np.flatnonzero(counts>=3);keep=keep[keep!=0];m=np.isin(z,keep);m2=np.asarray(Image.fromarray(m.astype(np.uint8)*255).resize((256,256),Image.Resampling.NEAREST))>0
  yy,xx=np.where(m2);record={'name':name,'nominal_payload_crop_xyxy':crops,'green_background_fraction':float(green.mean()),'chroma_analyzable':bool(green.mean()>=.25),'foreground_pixels':int(m.sum()),'components_ge3_4connected':int(len(keep)),'resized_foreground_pixels':int(m2.sum()),'normalized_center_xy':[float(xx.mean()/256),float(yy.mean()/256)]if len(xx)else None}
  yield record,m2
def compare(M,records,a,b):
 x,y=M[a],M[b];ok=records[a]['chroma_analyzable']and records[b]['chroma_analyzable']and x.any()and y.any();
 return {'fraction_inside':float((x&y).sum()/x.sum())if ok else None,'center_offset_norm':float(np.linalg.norm(np.array(records[a]['normalized_center_xy'])-records[b]['normalized_center_xy']))if ok else None,'intersection_pixels_256':int((x&y).sum())if ok else None}
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--out',type=Path,required=True);a=p.parse_args();R=a.root;cfg=json.loads((R/'acquisition-seal.json').read_text());out=[]
 for row in cfg['rows']:
  if row['arm']not in ['A','B3']:continue
  f=R/row['raw'];assert sha(f)==row['raw_sha256'];rgb=np.asarray(Image.open(f).convert('RGB'));records={};M={}
  for q,m in cells(rgb):records[q['name']]=q;M[q['name']]=m
  containment={f'{x}_inside_{y}':compare(M,records,x,y)for x,y in [('PUPIL','IRIS'),('HIGHLIGHTS','IRIS'),('IRIS','SCLERA')]};targets={'PUPIL_inside_IRIS':.90,'HIGHLIGHTS_inside_IRIS':.90,'IRIS_inside_SCLERA':.85};gates={k:(containment[k]['fraction_inside']is not None and containment[k]['fraction_inside']>=v)for k,v in targets.items()};out.append({'role':row['role'],'arm':row['arm'],'sha256':row['raw_sha256'],'actual_size':[rgb.shape[1],rgb.shape[0]],'tiles':list(records.values()),'all12_chroma_analyzable':all(q['chroma_analyzable']for q in records.values()),'mask_proxy_containment':containment,'numeric_proxy_gates':gates,'scope':'Nominal equal-grid payload coordinates only; semantics/layout must be independently verified before interpreting as actual part masks.'})
 z={'acquisition_seal_sha256':sha(R/'acquisition-seal.json'),'source_sha256':sha(__file__),'thresholds':{'green':'G>145, G-R>40, G-B>35','min_background_fraction':.25,'component_min_pixels':3,'resized_mask':[256,256],'crop':'top12% + ceil(2% cell perimeter), equal grid floor endpoints','connectivity':'4-neighbor'},'rows':out};a.out.write_text(json.dumps(z,indent=2)+'\n')
 for r in out:print(r['role'],r['arm'],'readiness',sum(x['chroma_analyzable']for x in r['tiles']),'/12','raw proxy',{k:v['fraction_inside']for k,v in r['mask_proxy_containment'].items()},r['numeric_proxy_gates'])
if __name__=='__main__':main()
