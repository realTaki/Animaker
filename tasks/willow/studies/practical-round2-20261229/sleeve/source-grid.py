import sys,numpy as np,json
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,'frozen-kit/base/qa');from posed_glb import PosedGLB;from render_views import Camera,draw
g=json.load(open('preflight/source-gauge.json'))['body_sheet']; orig=Image.open(__import__('os').path.expandvars('${ANIMAKE_REPO}/tasks/willow/inputs/views/body/full-body-four-view.png')).convert('RGB').resize((1350,900))
m=PosedGLB('run/willow-r2-v5b.glb'); parts=list(m.parts())
p=[v for v in parts if v.name.startswith(('coat sleeve','turned sleeve cuff','off-shoulder turned collar'))]
rects=[(20,230,380,480),(395,230,695,480),(735,230,960,480),(1010,230,1320,480)]
out=Image.new('RGB',(sum((r[2]-r[0])*2 for r in rects), (250*2)*2+40),'white'); drawd=ImageDraw.Draw(out)
for j,rect in enumerate(rects):
 x0,y0,x1,y1=rect;_,_,ax,gy,cy=g['anchor_rows'][j];yaw=g['yaw_nominal'][j];ppm=(gy-cy)/1.7
 t=np.array([np.cos(np.radians(yaw)),0,-np.sin(np.radians(yaw))])*((.5*(x0+x1)-ax)/ppm);t[1]=(gy-.5*(y0+y1))/ppm
 cam=Camera(t,(y1-y0)/ppm,yaw,size=(y1-y0,x1-x0))
 mask=draw(p,cam,passes=())['mask'];from scipy.ndimage import binary_erosion
 e=mask&~binary_erosion(mask)
 a=np.array(orig.crop(rect));b=a.copy();b[e]=[0,100,220]
 x=sum((r[2]-r[0])*2 for r in rects[:j]);out.paste(Image.fromarray(a).resize(((x1-x0)*2,(y1-y0)*2)),(x,20));out.paste(Image.fromarray(b).resize(((x1-x0)*2,(y1-y0)*2)),(x,540))
 for xx in range((x0//10+1)*10,x1,10):
  tx=x+2*(xx-x0);drawd.line((tx,20,tx,520),fill=(0,130,140),width=1)
  if xx%20==0:drawd.text((tx+2,20),str(xx),fill='black')
 for yy in range((y0//10+1)*10,y1,10):
  ty=20+2*(yy-y0);drawd.line((x,ty,x+(x1-x0)*2,ty),fill=(0,130,140),width=1)
  drawd.text((x+2,ty+1),str(yy),fill='black')
 drawd.text((x+10,3),f'{yaw} deg, actual source',fill='black')
out.save('sleeve/source-sleeve-grid.jpg',quality=93)
