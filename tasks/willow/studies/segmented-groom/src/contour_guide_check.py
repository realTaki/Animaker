"""Manual observed contours on genuine source frames vs actual GLB part-ID projections.
Nominal crown-aligned source registration; not calibrated rigid 3D truth."""
import os
import json,math,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parent.parent;D=P/'dist';O=P/'observations'
# Explicit crop coordinates on genuine reference frames (not fitted to model).
# Exclude cut/clipped lower contours; the face/neck/hair edge is separately observed.
obs={
239:{'yaw':0,'crown':[278,59],'outer':[[89,198],[112,153],[143,107],[179,75],[220,54],[262,54],[296,53],[342,63],[388,87],[421,121],[448,167],[473,207],[495,251],[510,289],[498,327],[472,348],[501,371],[528,377],[551,360]],'inner':[[150,376],[133,351],[127,323],[129,295],[143,269],[170,244],[195,224],[216,184],[230,162],[236,200],[253,246],[277,279],[299,294],[278,276],[270,256],[301,281],[333,288],[355,280],[374,285],[397,295],[415,312],[419,335],[406,359]]},
299:{'yaw':43,'crown':[197,65],'outer':[[91,244],[84,200],[100,155],[123,117],[152,85],[190,66],[234,59],[284,53],[332,55],[380,69],[418,91],[447,124],[467,171],[479,220],[480,277],[484,335],[492,356],[481,380],[452,399],[487,432],[516,478],[542,532]],'inner':[[98,377],[87,359],[85,331],[92,295],[100,270],[109,250],[119,265],[137,289],[164,295],[148,278],[171,275],[181,283],[211,286],[233,286],[264,287],[267,318],[255,355],[278,338],[301,316],[309,350]]},
319:{'yaw':86,'crown':[179,73],'outer':[[94,282],[83,251],[85,215],[96,172],[117,130],[144,98],[179,71],[222,57],[270,53],[318,55],[366,67],[407,92],[438,129],[459,173],[473,229],[476,287],[479,343],[490,403],[509,453],[532,505],[540,550]],'inner':[[99,290],[112,282],[128,284],[142,287],[155,278],[177,281],[187,287],[187,310],[185,344],[205,332],[222,309],[233,286],[245,349],[270,367]]},
379:{'yaw':180,'crown':[281,61],'outer':[[151,161],[176,119],[204,85],[246,60],[280,57],[314,59],[351,77],[383,107],[409,147],[437,192],[469,236],[487,279],[483,303],[467,327],[495,363],[506,397],[498,416],[527,460],[544,499],[557,532],[550,553],[536,570]],'inner':[]},
419:{'yaw':-86,'crown':[380,81],'outer':[[108,241],[115,190],[135,146],[168,111],[209,82],[252,64],[299,58],[341,65],[380,79],[412,97],[438,124],[457,160],[469,203],[468,244],[453,280],[449,291]],'inner':[[448,286],[433,287],[424,273],[414,280],[401,288],[397,316],[402,348],[409,363],[389,364],[373,350],[355,332],[347,359],[348,398],[363,447],[379,468],[374,480]]},
439:{'yaw':-43,'crown':[339,79],'outer':[[100,280],[109,228],[117,177],[143,132],[178,99],[218,76],[268,63],[310,65],[339,79],[373,83],[406,106],[434,143],[450,187],[464,238],[468,288],[461,328],[449,355]],'inner':[[270,361],[244,351],[231,329],[223,294],[233,268],[258,247],[283,219],[309,179],[338,129],[348,190],[364,240],[386,271],[400,284],[418,276],[429,286],[451,301],[453,343],[460,369]]}}
# Fixed crown location based on actual scalp/cowlick attachment. Scale from genuine F239
# ~450px crown-to-chin, actual selected head ~.292m at fixed ortho .46/374m.
scale=.292*374/(.46*450)
ROOT=np.array([0,1.783,.014]);W=295;H=374
head=json.loads(Path(os.environ['WILLOW_HEAD_MESH']).read_text())[0];pp=np.array(head['P']);nose=pp[(abs(pp[:,0])<.02)&(pp[:,1]>1.55)&(pp[:,1]<1.60)];nose=nose[np.argmax(nose[:,2])]
# Actual facial anchor observed in original crop; independent from hair and candidate.
NOSES={239:[284,382],299:[109,382],319:[79,377],419:[473,364],439:[411,362]}
print('Actual fixed nose anchor',nose)
id=sys.argv[1]if len(sys.argv)>1 else'G5';exact_crossing=len(sys.argv)>2 and sys.argv[2]=='crossing';suffix='-crossing' if exact_crossing else '';raw=np.array(Image.open(D/f'actual-{id}{suffix}.png').convert('RGB'));
if exact_crossing:
 for v,yaw in zip(obs.values(),[0,45,90,180,-90,-45]):v['yaw']=yaw
font=lambda n,b=False:ImageFont.truetype(f'/usr/share/fonts/truetype/liberation/LiberationSans-{"Bold"if b else"Regular"}.ttf',n)
B=Image.new('RGB',(1770,2*404+100),(29,36,48));dr=ImageDraw.Draw(B);dr.text((15,12),f'{id} | ACTUAL VISIBLE OUTER AND HAIRLINE CURVES',font=font(29,True),fill='white')
dr.text((15,55),'Orange = manually observed source points; cyan = actual GLB ID edge. Fixed anatomy/scale registration, nominal yaws, no calibrated truth.',font=font(17),fill=(200,210,225))
allr=[]
for j,(f,v) in enumerate(obs.items()):
 a=np.deg2rad(v['yaw']);right=np.array([np.cos(a),0,-np.sin(a)]);anchor=np.array([W/2+(ROOT@right)*H/.46,H/2-(ROOT[1]-1.612)*H/.46]);shift=anchor-np.array(v['crown'])*scale
 if f in NOSES:
  a2=np.array([W/2+(nose@right)*H/.46,H/2-(nose[1]-1.612)*H/.46]);shift=a2-np.array(NOSES[f])*scale
 else:
  shift=np.array([W/2-280*scale,47.5-56*scale])
 src=Image.open(O/f'head-f{f:03}-crop.png').resize((round(560*scale),round(720*scale)),Image.Resampling.LANCZOS)
 im=Image.new('RGB',(W,H),(210,210,208));im.paste(src,tuple(np.round(shift).astype(int)))
 rgb=raw[4*H:5*H,j*W:(j+1)*W];hred=np.max(abs(rgb.astype(int)-np.array([234,20,59])),2)<18;bg=np.max(abs(rgb.astype(int)-np.array([210,210,208])),2)<12;hair=~(hred|bg)
 # Actual model geometry edges: silhouette against backdrop, or visible hair/skin boundary.
 outer=hair&ndimage.binary_dilation(bg);inner=hair&ndimage.binary_dilation(hred)
 pts=[np.array(v['outer'])*scale+shift,np.array(v['inner']).reshape(-1,2)*scale+shift]
 row={'frame':f,'yaw_nominal':v['yaw'],'source_scale':scale,'source_shift_px':shift.tolist()}
 dr1=ImageDraw.Draw(im);color=(45,217,205)
 for k,(mask,points)in enumerate(zip([outer,inner],pts)):
  yy,xx=np.where(mask);valid=(points[:,0]>=0)&(points[:,0]<W)&(points[:,1]>=0)&(points[:,1]<H);p=points[valid]
  val=cKDTree(np.c_[xx,yy]).query(p)[0]if len(p)and len(xx) else np.array([])
  row['outer'if k==0 else'inner']={'n':int(len(val)),'mae_px':float(val.mean())if len(val)else None,'p95_px':float(np.percentile(val,95))if len(val)else None}
  for x,y in zip(xx,yy):dr1.point((x,y),fill=color)
  if len(p)>1:dr1.line([tuple(q)for q in p],fill=(255,109,51),width=2)
  for x,y in p:dr1.ellipse((x-2,y-2,x+2,y+2),fill=(255,166,54))
 x=j*W;y=100;dr.text((x+7,y+2),f'f{f} {v["yaw"]:+}°',font=font(18,True),fill='white');B.paste(im,(x,y+30))
 model=Image.fromarray(raw[0:H,j*W:(j+1)*W])
 d2=ImageDraw.Draw(model)
 for pp in pts:
  pp=pp[(pp[:,0]>=0)&(pp[:,0]<W)&(pp[:,1]>=0)&(pp[:,1]<H)]
  if len(pp)>1:d2.line([tuple(q)for q in pp],fill=(255,119,48),width=2)
  for xx,yy in pp:d2.ellipse((xx-2,yy-2,xx+2,yy+2),fill=(255,166,54))
 y+=404;dr.text((x+7,y+3),f'Outer {row["outer"]["mae_px"]:.1f}px | Hairline '+(f'{row["inner"]["mae_px"]:.1f}px' if row["inner"]["mae_px"] is not None else 'N/A'),font=font(16,True),fill='white');B.paste(model,(x,y+30))
 allr.append(row)
B.save(D/f'{id}{suffix}-actual-contour-overlay.jpg',quality=94,optimize=True)
(D/f'{id}{suffix}-contour-receipt.json').write_text(json.dumps({'source_frame_observations':obs,'fixed_registration':'single scale using actual F239 crown/chin and physical FB7 head, per-frame translation from actual fixed nose landmark on five visible facial views; rear scalp-center anchor. No candidate or cowlick-based pose fit. Source angle unknown.', 'rows':allr},indent=2)+'\n')
print(allr)
