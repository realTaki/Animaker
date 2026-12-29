from source import *
from render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont
r=J(D/'result.json');m,s=source();F='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';B='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def f(n,b=False):return ImageFont.truetype(B if b else F,n)
def color(v):
 # Shared, physically measured log-distortion legend across all charts/arms.
 colors=np.asarray([[30,54,126],[51,126,181],[56,180,159],[229,219,112],[207,77,42]],float)
 val=np.clip(v/2,0,1)*4;i=np.minimum(np.floor(val).astype(int),3);a=val-i
 return ((1-a[...,None])*colors[i]+a[...,None]*colors[i+1]).astype(np.uint8)
def uvpic(uv,I,z,N):
 im=Image.new('RGB',(N,N),'#f0f3f6');d=ImageDraw.Draw(im);p=np.column_stack([uv[:,0],1-uv[:,1]])*(N-3)+1
 co=color(z)
 for row,col in zip(I,co):d.polygon([tuple(x)for x in p[row]],fill=tuple(col))
 return np.asarray(im)
def shape(P,I,z,role,N):
 center=(P.min(0)+P.max(0))*.5;span=float(np.ptp(P,axis=0).max()*1.12);cam=Camera(center,span,180 if role=='posterior'else 0,5,(N,N));hit,bary,near=raster(cam(P),I,(N,N),False)
 co=color(z);im=np.full((N,N,3),240,np.uint8);mask=hit>=0;im[mask]=co[hit[mask]]
 # Actual geometric flat shaded shape modulates same per-face measured scalar.
 cl=clay(P,I,hit,cam);im[mask]=(im[mask].astype(float)*(.64+.36*cl[mask,:].astype(float)/255)).astype(np.uint8)
 return im
def context(x0,role,N):
 P=s['P'].astype(float);I=s['F'];cam=Camera((P.min(0)+P.max(0))*.5,float(np.ptp(P,axis=0).max()*1.15),180 if role=='posterior'else 0,5,(N,N));hit,_,_=raster(cam(P),I,(N,N),False);img=clay(P,I,hit,cam);sel=np.zeros(len(I),bool);sel[x0['sourceFaceIDs']]=True;mask=(hit>=0)&sel[np.maximum(hit,0)];v=img[mask].astype(float);img[mask]=(.42*v+.58*np.asarray([54,161,157])).astype(np.uint8);return img
def draw_board(metric,filename,head,sub):
 N=240;W=1310;H=780;im=Image.new('RGB',(W,H),'#f4f7f8');d=ImageDraw.Draw(im);ink='#173141';mut='#526876'
 d.text((20,16),head,font=f(31,True),fill=ink);d.text((20,58),sub,font=f(18),fill=mut)
 labels=['Actual source chart','A uniform UV','B mean-value UV','A on actual geometry','B on actual geometry']
 for i,k in enumerate(labels):d.text((19+i*255,98),k,font=f(18,True),fill=ink)
 for j,(role,u)in enumerate(r['roles'].items()):
  y=135+j*296;x0=np.load(D/'private-source'/f'{role}.npz');data={}
  for a in 'AB':
   z=np.load(D/'private-evaluation'/f'{role}-{a}.npz');data[a]=(z['actualReadbackUV'],z[metric])
  pictures=[context(x0,role,N),uvpic(data['A'][0],x0['I'],data['A'][1],N),uvpic(data['B'][0],x0['I'],data['B'][1],N),shape(x0['P'].astype(float),x0['I'],data['A'][1],role,N),shape(x0['P'].astype(float),x0['I'],data['B'][1],role,N)]
  for k,p in enumerate(pictures):im.paste(Image.fromarray(p),(20+k*255,y))
  key='actualConformalLogRatioStats'if metric=='conformalLog'else 'actualAbsLogAreaRatioStats';a=u['A'][key];b=u['B'][key]
  d.text((20,y+244),role.capitalize()+f' | {len(x0["I"]):,}T',font=f(20,True),fill=ink)
  d.text((275,y+244),f'Weighted mean: {a["sourceAreaWeightedMean"]:.3f}',font=f(17),fill=ink)
  d.text((530,y+244),f'Weighted mean: {b["sourceAreaWeightedMean"]:.3f}',font=f(17),fill=ink)
  d.text((785,y+244),f'P95: {a["sourceAreaWeightedP95"]:.3f}',font=f(17),fill=ink)
  d.text((1040,y+244),f'P95: {b["sourceAreaWeightedP95"]:.3f}',font=f(17),fill=ink)
 # fixed scale 0..2 (log), values >2 clipped for visualization only
 d.text((22,729),'Shared log scale:',font=f(17,True),fill=ink)
 v=np.linspace(0,2,230);a=color(v);im.paste(Image.fromarray(np.repeat(a[None,:,:],15,axis=0)),(162,733))
 d.text((162,750),'0',font=f(15),fill=ink);d.text((375,750),'2+',font=f(15),fill=ink)
 d.text((420,728),'Actual original geometry, different UV only. All four charts zero flips and zero positive overlap.',font=f(17),fill=ink)
 im.save(D/filename,quality=95,subsampling=0)
draw_board('conformalLog','actual-disk-uv-conformal.jpg','Actual native disk chart UV | angular distortion','Both charts use the identical fixed arclength circle. B reduces mean conformal log distortion; no whole head atlas.')
draw_board('absAreaLog','actual-disk-uv-area.jpg','Actual native disk chart UV | area distortion','Same real source charts and metric scale. B rear area-weighted mean worsens > locked 10%; forehead improves.')
print('boards',S(D/'actual-disk-uv-conformal.jpg'),S(D/'actual-disk-uv-area.jpg'))
