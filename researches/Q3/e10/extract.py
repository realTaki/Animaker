"""Fixed nominal-gauge image sheet parser; no per-panel recentering or correction."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
N=512
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def masks(path):
 with Image.open(path) as im:
  original=im.size
  if abs(original[0]/original[1]/1.5-1)>.03:raise ValueError(f'aspect outside 3%: {original}')
  a=np.asarray(im.convert('RGB').resize((1536,1024),Image.Resampling.LANCZOS) if original!=(1536,1024) else im.convert('RGB'))
 out=[];meta=[];border=np.zeros((N,N),bool);border[:2]=border[-2:]=True;border[:,:2]=border[:,-2:]=True
 for i in range(6):
  y,x=divmod(i,3);tile=a[y*N:(y+1)*N,x*N:(x+1)*N];m=tile.min(-1)<230
  y,x=np.nonzero(m);area=float(m.mean());bp=float(m[border].mean())
  meta.append(dict(ordinal=i+1,area_fraction=area,border_fraction=bp,foreground_pixels=int(m.sum()),bbox_xyxy_exclusive=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None,centroid_xy=[float(x.mean()+.5),float(y.mean()+.5)] if len(x) else None,admissible=bool(.03<=area<=.75 and bp<=.02),mask_sha256=hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest()))
  out.append(m)
 m=np.asarray(out);small=m.reshape(6,128,4,128,4).sum((2,4))>=8
 return m,small,dict(original_size=list(original),normalized_size=[1536,1024],source_sha256=sha(path),panels=meta,passed=all(d['admissible'] for d in meta))
def comparison(a,b):
 inter=np.count_nonzero(a&b);union=np.count_nonzero(a|b)
 return dict(iou=float(inter/union) if union else None,source_missed_fraction=float(np.count_nonzero(a&~b)/a.sum()) if a.any() else None,generated_extra_fraction_of_source=float(np.count_nonzero(b&~a)/a.sum()) if a.any() else None,source_pixels=int(a.sum()),generated_pixels=int(b.sum()))
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--generated',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists();a.out.mkdir(mode=0o700)
 n,ns,nr=masks(a.native);assert nr['passed']
 np.savez_compressed(a.out/'native.npz',mask512=n,mask128=ns)
 r={'native':nr,'generated':None,'direct_drift':[],'opposite_orthographic_pairs':[]}
 if a.generated:
  try:g,gs,gr=masks(a.generated)
  except ValueError as exc:gr={'source_sha256':sha(a.generated),'passed':False,'admission_failure':str(exc)};g=None
  r['generated']=gr
  if g is not None:
   np.savez_compressed(a.out/'generated.npz',mask512=g,mask128=gs)
   for i,(x,y) in enumerate(zip(n,g,strict=True)):
    z=comparison(x,y);nbox=nr['panels'][i]['bbox_xyxy_exclusive'];gbox=gr['panels'][i]['bbox_xyxy_exclusive'];nc=nr['panels'][i]['centroid_xy'];gc=gr['panels'][i]['centroid_xy']
    r['direct_drift'].append(dict(ordinal=i+1,**z,bbox_delta_px=[b-a for a,b in zip(nbox,gbox)] if nbox and gbox else None,centroid_delta_px=[b-a for a,b in zip(nc,gc)] if nc and gc else None))
   for x,y in [(0,5),(2,4)]:
    r['opposite_orthographic_pairs'].append(dict(ordinals=[x+1,y+1],native=comparison(n[x],n[y][:,::-1]),generated=comparison(g[x],g[y][:,::-1])))
   vs=[v['iou'] for v in r['direct_drift'] if v['iou'] is not None]
   r['mean_direct_iou']=float(np.mean(vs)) if vs else None
 (a.out/'extraction.json').write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__': main()
