"""Actual saved source geometry and reference labels, no new pose or contact prediction."""
from source import *
from render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
q=J(D/'qualification.json');o=q['actualSourceRoles']['Willow'];row=o['actualDevelopmentRows'][0];f=D/'private-development/W-default-worlds.npz';assert S(f)==row['actualPrivateComponentWorldsSHA256'];world=np.load(f)
def pair(rid):
 x=next(v for v in row['actualPairRows']if v['pairID']==rid);r=o['actualFixedPairMetadata'][rid];p={}
 for k in ('outer','inner'):
  n=r['actual'+k.capitalize()+'ComponentKey'];c=o['actualSourceOriginalComponents'][n];z=D/'private-components'/f'{n}.npz';assert S(z)==c['actualPrivateSourceComponentSHA256'];v=np.load(z);p[k]=(world[n],v['F'],c['part'])
 x0=p['inner'][0][r['actualInnerLocalSampleIndices']];return x,r,p,x0
def render(x,r,p,pts,yaw,pitch,N=302):
 # actual source pair geometry only; x-ray labels show source samples even
 # if projected behind another original surface. Not a literal visibility claim.
 A,F,_=p['outer'];B,G,_=p['inner'];center=(B.min(0)+B.max(0))/2
 span=max(.14,float(np.ptp(B,axis=0).max()*2.1));cam=Camera(center,span,yaw,pitch,(N,N))
 h0=raster(cam(A),F,(N,N),False)[0];h1=raster(cam(B),G,(N,N),False)[0];a=h0>=0;b=h1>=0;img=np.full((N,N,3),247,np.uint8)
 shade=clay(A,F,h0,cam);img[a]=(.50*shade[a].astype(float)+.50*np.array([111,165,191])).astype(np.uint8)
 shade=clay(B,G,h1,cam);img[b]=(.32*shade[b].astype(float)+.68*np.array([231,170,100])).astype(np.uint8)
 img[a&~binary_erosion(a)]=[50,101,131];img[b&~binary_erosion(b)]=[157,91,44]
 I=Image.fromarray(img);d=ImageDraw.Draw(I);p0=cam(pts)
 for z,l in zip(p0,x['actualIndependentReferenceSamples']):
  xx,yy=z[:2];cl={'outside':'#246cbb','inside':'#d52b4b','unknown':'#f5c04f'}[l['label']]
  if 0<=xx<N and 0<=yy<N:d.ellipse((xx-3,yy-3,xx+3,yy+3),fill=cl,outline='white',width=1)
 return I
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def ft(n,b=False):return ImageFont.truetype(bold if b else font,n)
W,H=1320,710;im=Image.new('RGB',(W,H),'#f4f6f8');d=ImageDraw.Draw(im);ink='#173142';mut='#46616e'
d.text((24,18),'Actual source qualification | nested AABB is not solid containment',font=ft(34,True),fill=ink)
d.text((25,57),'18 fixed native clothing / hair / ear pairs; 29 eligible pair-states, 928 actual inner-surface samples.',font=ft(21),fill=ink)
d.text((25,89),'Strict-zero cases: 384/384 confident outside; zero inside. Source support gate fails, no candidate or held test.',font=ft(20,True),fill='#aa4436')
for j,(rid,yaws)in enumerate((('W-front-cheek-ear-r',[-90,-38]),('W-scalp-ear-l',[90,38]))):
 x,r,p,pts=pair(rid);xx=22+j*653;d.rounded_rectangle((xx,132,xx+636,571),radius=12,fill='#ffffff',outline='#d4dfe6')
 d.text((xx+10,147),p['outer'][2].replace('/0','')+' vs '+p['inner'][2].replace('/0',''),font=ft(20,True),fill=ink)
 d.text((xx+10,177),f'Rest AABB gap {1000*r["actualFixedRestNestedAABBGapM"]:.2f}mm; proper crossing pairs {x["actualSourceStrictCrossCount"]}',font=ft(18),fill=ink)
 for k,yaw in enumerate(yaws):im.paste(render(x,r,p,pts,yaw,10),(xx+10+k*312,207))
 d.text((xx+10,525),f'Signed-winding sampled reference: inside {x["actualConfidentInside"]}, outside {x["actualConfidentOutside"]}, unknown {x["actualUnknown"]}',font=ft(18,True),fill=ink)
d.text((24,593),'Actual saved native component geometry (x-ray): blue silhouette outer; orange silhouette inner.',font=ft(20),fill=ink)
d.text((24,626),'Blue dots = confident outside; red = confident inside; yellow = unknown near outer boundary.',font=ft(19),fill=mut)
d.text((24,660),'Actual original surface samples only. No continuous containment, art, defect or native ray-candidate claim.',font=ft(19,True),fill=ink)
im.save(D/'actual-source-containment-stop-board.jpg',quality=95,subsampling=0)
print(S(D/'actual-source-containment-stop-board.jpg'))
