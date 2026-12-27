"""Extract a calibrated, rigidly framed silhouette sweep from a plain-background
video. Requires reviewed frame/yaw settings and one front-view head scale; it
does not infer them from elapsed time. Save masks and inspect them first.
"""
import io,json,subprocess,argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd

def curve(im,head_h):
 rgb=np.asarray(im.convert('RGB')).astype(float);h,w=rgb.shape[:2];bg=np.median(np.concatenate([rgb[:8].reshape(-1,3),rgb[:h//2,:w//16].reshape(-1,3),rgb[:h//2,-w//16:].reshape(-1,3)]),axis=0)
 fg=np.linalg.norm(rgb-bg,axis=2)>27
 lab,num=nd.label(nd.binary_closing(fg,iterations=2));areas=np.bincount(lab.ravel())[1:]
 if not len(areas):raise ValueError('No measurable foreground')
 fg=nd.binary_fill_holes(lab==1+np.argmax(areas));y,x=np.nonzero(fg);top=int(np.min(y));xs=[]
 for f in np.linspace(.18,.26,9):
  row=np.where(fg[round(top+f*head_h)])[0];xs.append(.5*(row.min()+row.max()))
 cx=float(np.mean(xs));rows=[]
 for k in range(3,100):
  f=k/100;row=np.where(fg[round(top+f*head_h)])[0]
  if row.size:rows.append([f,round((row[0]-cx)/head_h,5),round((row[-1]-cx)/head_h,5)])
 return top,cx,rows,fg
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('poses',type=Path);p.add_argument('output',type=Path);a=p.parse_args();j=json.loads(a.poses.read_text());a.output.mkdir(parents=True,exist_ok=True)
 H=j['registration']['frontalHeadHeightPx'];views={}
 for key,v in j['views'].items():
  frm=v['frame'];f=a.output/f'{frm:03d}.png'
  cmd=['ffmpeg','-loglevel','error','-threads','1','-i',str(a.video),'-vf',f'select=eq(n\\,{frm})','-frames:v','1','-f','image2pipe','-c:v','png','pipe:1']
  im=Image.open(io.BytesIO(subprocess.check_output(cmd))).convert('RGB');im.save(f)
  top,cx,rows,fg=curve(im,H);Image.fromarray((fg*255).astype(np.uint8)).save(a.output/f'{frm:03d}-mask.png');views[key]={'frame':frm,'tentative_yaw':v['yaw'],'source_crown_y':top,'source_vault_center_x':cx,'source_curve':rows}
 (a.output/'curves.json').write_text(json.dumps({'registration':{'guide_h_px':H},'views':views},separators=(',',':'))+'\n')
