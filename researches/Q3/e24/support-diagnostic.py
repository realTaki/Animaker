"""Read-only exact raw support count of frozen two proposed rails; no lift interpolation or hidden truth or fitting."""
import os,sys,json,hashlib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
D0=Path(__file__).resolve().parent;U=Path(sys.argv[1]);sys.path.insert(0,str(U/'scripts'));os.environ['HAIR_PROJECT']=str(D0/'fit-input')
from base import *
import geo
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
 rec=json.load(open(D0/'sheet-fit-receipt-private.json'));assert rec['status'].startswith('prefit STOP')
 k,a,b,sink=geo.SHEET['tail'];a,b=[geo.snap(geo.curve(geo.rd(s),30),k)for s in(a,b)];a[-1]=b[-1]=(a[-1]+b[-1])/2;tn=geo.unit(b-a+1e-9);ins=np.minimum(1.2,np.linalg.norm(b-a,axis=1)*.25)[:,None]
 z=np.load(R+'work/hair.npz');d=np.abs((z['k']-k+NF//2)%NF-NF//2)<=15;P=z['P'][d];u,_=proj(P,k);tree=cKDTree(u)
 data={}
 for nm,q in [('A-first',a+tn*ins),('B-second',b-tn*ins)]:
  counts=np.array([len(x)for x in tree.query_ball_point(q,3.)]);data[nm]={'raw_supported':int((counts>=5).sum()),'total':len(q),'min_count':int(counts.min()),'median_count':float(np.median(counts)),'max_count':int(counts.max()),'ray_cloud_points_within_window':len(P),'per_station_counts':counts.tolist()}
  np.savez(D0/f'{nm}-support-private.npz',q=q,counts=counts)
 assert data['A-first']['raw_supported']==16
 out={'scope':'After prefit stop, exact same upstream snap and raw >=5 support count within 3px from fixed already-cleaned cloud. First rail matches actual failed Field.lift; second support-only diagnostic (not actual lift, never called in original stopped sheet). No thresholds changed, no source truth, no candidate or held.','actual_fit_stop_sha':sha(D0/'sheet-fit-receipt-private.json'),'actual_cleaned_cloud_sha':sha(R+'work/hair.npz'),'support':data}
 (D0/'support-diagnostic-private.json').write_text(json.dumps(out,indent=2)+'\n')
 # Private original actual train RGB with true observed guide sample support and projected estimated flow cloud points.
 rgb=np.asarray(frames()[k])[:,:,::-1].copy();im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
 for x,p in enumerate(u[::4]):
  xx,yy=p
  if 0<=xx<512 and 0<=yy<512:draw.point((float(xx),float(yy)),fill='#9087ac')
 for nm,color in [('A-first','#2b8e70'),('B-second','#2d83b6')]:
  z=np.load(D0/f'{nm}-support-private.npz');draw.line([tuple(q)for q in z['q']],fill=color,width=1)
  for (x,y),c in zip(z['q'],z['counts']):
   co='#15896e' if c>=5 else '#bd2a3c'
   draw.ellipse((x-3,y-3,x+3,y+3),fill=co)
 fo=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n);board=Image.new('RGB',(1060,650),'#f7f4ee');dr=ImageDraw.Draw(board);dr.text((15,8),'PRIVATE | actual frame and upstream rail point qualification',font=fo(31),fill='#233849')
 dr.text((15,50),'Green >=5 local estimated ray points within 3 px; red below. Purple sparse projected estimated cloud.',font=fo(19),fill='#233849')
 board.paste(Image.fromarray(rgb),(12,85));board.paste(im,(536,85))
 dr.text((15,606),'Original isolated training RGB, exact native source texture',font=fo(19),fill='#233849')
 dr.text((540,603),f"First actual lift {data['A-first']['raw_supported']}/30; second diagnostic {data['B-second']['raw_supported']}/30",font=fo(19),fill='#233849')
 dr.text((15,630),'Source physical geometry was never used for optical-flow depth or support counts. No A/B candidate.',font=fo(16),fill='#555b64')
 board.save(D0/'private-support-diagnostic.jpg',quality=92)
 print(out,flush=True)
