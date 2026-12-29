"""Source-traced Pilot lock guides. Common crown rail stations follow real adapted scalp; lower rails independent.
Source f0/f89/f138 (hair head) and f480/f544/f608 (whole role length) are actual AI/author references,
not calibrated geometry. Depth from target host support and declared authored spatial priors."""
from pathlib import Path
import json,sys,time,hashlib,collections
import numpy as np
from scipy.interpolate import PchipInterpolator
D=Path(__file__).parent;START=time.monotonic()
head=json.load(open(D/'stage/head.json'));mesh=head['meshes'][0];P=np.asarray(mesh['P']);T=np.asarray(mesh['I']);skin=P[T]
host=[]
for q in head['meshes']:
 if q['name'].startswith(('Head','Ear','Neck')):host.extend(np.array(q['P'])[np.array(q['I'])])
body=json.load(open(D/'stage/body-third.json'))
# Body field and the final outer coat surface are actual host, not original donor hair data.
for m in body['meshes']:
 if m['name'].startswith(('Torso','Long coat')):
  p=np.asarray(m['P']).reshape(-1,3);f=np.asarray(m['I']).reshape(-1,3)
  host.extend(p[f])
host=np.asarray(host);hostXY=host[:,:,:2];hu=hostXY[:,1]-hostXY[:,0];hv=hostXY[:,2]-hostXY[:,0];den=hu[:,0]*hv[:,1]-hu[:,1]*hv[:,0]
def depth(x,y,side=1):
 dx=np.array([x,y])-hostXY[:,0]
 b=np.divide(dx[:,0]*hv[:,1]-dx[:,1]*hv[:,0],den,out=np.zeros(len(den)),where=abs(den)>1e-14)
 c=np.divide(hu[:,0]*dx[:,1]-hu[:,1]*dx[:,0],den,out=np.zeros(len(den)),where=abs(den)>1e-14)
 good=(abs(den)>1e-14)&(b>=-1e-8)&(c>=-1e-8)&(b+c<=1+1e-8)
 if not good.any():return None
 z=((1-b-c)*host[:,0,2]+b*host[:,1,2]+c*host[:,2,2])[good];return float(z.max()if side>0 else z.min())
def section(y):
 out=[]
 # triangle-plane segment chord, original raw triangle planes
 for tri in skin:
  q=[]
  for j in range(3):
   a,b=tri[j],tri[(j+1)%3]
   if (a[1]-y)*(b[1]-y)<0:q.append((a+(b-a)*(y-a[1])/(b[1]-a[1]))[[0,2]])
  if len(q)==2 and np.linalg.norm(q[0]-q[1])>1e-10:out.append(q)
 return np.asarray(out)
sec_cache={}
def host_rail(y,phi,gap=.0075):
 if y not in sec_cache:
  s=section(y);assert len(s),y
  a=s.reshape(-1,2);c=(a.min(0)+a.max(0))/2;sec_cache[y]=(s,c)
 s,c=sec_cache[y];a,b=s[:,0]-c,s[:,1]-c;r=b-a
 f=np.radians(phi);direction=np.array([np.sin(f),np.cos(f)])
 cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
 det=cross(direction,r);dd=np.divide(cross(a,r),det,out=np.zeros(len(det)),where=abs(det)>1e-12)
 uu=np.divide(cross(a,direction),det,out=np.zeros(len(det)),where=abs(det)>1e-12)
 ok=(abs(det)>1e-12)&(dd>0)&(uu>=-1e-9)&(uu<=1+1e-9);assert ok.any(),(y,phi)
 xz=c+dd[ok].max()*direction
 p=np.array([xz[0],y,xz[1]])
 # Normal from cranial center + radial at upper scalp. Increase at outer temples where actual hair silhouette is thicker.
 axis=np.array([direction[0],max(0,(y-1.58)/.085),direction[1]])
 axis/=np.linalg.norm(axis)
 return p+gap*axis
def sm(a,b,u):u=np.clip(u,0,1);u=u*u*(3-2*u);return a*(1-u)+b*u
def norm(x):return x/max(np.linalg.norm(x),1e-12)
scalp_apex=P[P[:,1].argmax()].copy();scalp_apex[1]+=.0065
# All crown leaves have exact same sampled rail rows at their common support regions.
crown_y=[None,1.664,1.660,1.651,1.638,1.620,1.600,1.580]
ct=np.array([0,.025,.055,.10,.16,.235,.32,.40])
# "Observed" refers to real reference labels only; all 3-D rail positions inferred from current actual host & observations.
rails={};spec=[];r0={}
bounds=[-105,-72,-48,-26,-5,17,39,72,105,129,153,177,201,225,255]
# Equivalent left extreme -105 to 255, same root support rail IDs.
for a in bounds:
 k='crown_'+str(a if a!=255 else -105)
 if k in r0:continue
 r0[k]=[scalp_apex]+[host_rail(y,a,.0078)for y in crown_y[1:]]
def crown_at(a):return np.array(r0['crown_'+str(a if a!=255 else -105)])
def finish_rail(left,right,lower_l,lower_r,ts,name,kind,outward,roof=None,back=None,blue=False):
 lt=np.r_[ct,ts];A=np.vstack([left,lower_l]);B=np.vstack([right,lower_r])
 assert len(A)==len(B)==len(lt) and np.all(np.diff(lt)>0)
 widths=np.linalg.norm(A-B,axis=1);cent=.5*(A+B)
 # Actual shared stations stay exact. Modest independent physical ridge/back, no inferred ellipse roll from 2 lines.
 frontH=np.minimum(widths*.095,.0050);backH=np.minimum(widths*.032,.0014)
 # Shallow broad crown roofs with coherent shared rail support, not round clumps.
 frontH[:8]=np.minimum(frontH[:8],.0028);backH[:8]=np.minimum(backH[:8],.0009)
 if kind=='fringe':frontH=np.minimum(widths*.10,.0035);backH=np.minimum(widths*.028,.0011);frontH[:8]=np.minimum(frontH[:8],.0028);backH[:8]=np.minimum(backH[:8],.0009)
 if kind=='under':frontH=np.minimum(widths*.10,.0035);backH=np.minimum(widths*.028,.0010)
 if roof is not None:frontH=np.minimum(frontH,roof)
 if back is not None:backH=np.minimum(backH,back)
 hint=[];centerline=cent
 for i,p in enumerate(cent):
  if i==0:hint.append(outward(cent[1],i,lt[i]).tolist());continue
  n=outward(p,i,lt[i]);hint.append(norm(n).tolist())
 keyL=name+'.left';keyR=name+'.right'
 rails[keyL]=[[float(t),l.tolist(),'inferred']for t,l in zip(lt,A)];rails[keyR]=[[float(t),r.tolist(),'inferred']for t,r in zip(lt,B)]
 spec.append({'name':name,'kind':kind,'left':keyL,'right':keyR,'stations':lt.tolist(),'frontHeight':[[float(t),float(h)]for t,h in zip(lt,frontH)],'backDepth':[[float(t),float(h)]for t,h in zip(lt,backH)],'outwardHint':[[float(t),h]for t,h in zip(lt,hint)],'centerline':cent.tolist(),'widths':widths.tolist(),'underblue':blue,'sharedCrownSourceBoundary':True})
# 6 irregular bangs. Real front f0 traced tip pixels (asymmetric), avoid cross-eye cover.
front_bounds=[-72,-48,-26,-5,17,39,72];tips=[(222,440),(266,432),(326,478),(374,485),(423,463),(475,444)]
for i,(a,b) in enumerate(zip(front_bounds[:-1],front_bounds[1:])):
 A,B=crown_at(a),crown_at(b);a0,b0=A[-1],B[-1];tipt=np.array([(tips[i][0]-360)*(.23/506),1.665-(tips[i][1]-181)*(.23/506),0.]);tipt[2]=(depth(tipt[0],tipt[1],1)or .075)+.009
 ts=np.array([.45,.50,.55,.61,.67,.73,.79,.85,.91,.96,1.]);L=[];RR=[]
 w0=b0-a0
 # Coherent common section translation, no per-rail depth clamp (Fringe06 had a severe projected width reversal).
 for t in ts:
  s=(t-.4)/.6;cy=(a0[1]+b0[1])*.5*(1-s)+tipt[1]*s
  mid=sm((a0+b0)/2,tipt,s);mid[1]=cy;mid[0]+=.003*np.sin(np.pi*s)*(1 if i in [1,2,3] else -.5)
  direction=norm(sm(norm(w0),np.array([1.,0,0]),s))
  half=np.linalg.norm(w0)*.5*(1-s**1.8)
  l=mid-direction*half;r=mid+direction*half
  support=[]
  for u0 in np.linspace(0,1,9):
   q=l+(r-l)*u0;z=depth(q[0],q[1],1)
   if z is not None:support.append(z+.0065-q[2])
  shift=max(0,max(support))if support else 0
  l[2]+=shift;r[2]+=shift
  if t==1:l=r=tipt.copy()
  L.append(l);RR.append(r)
 finish_rail(A,B,L,RR,ts,'Hair.Fringe.%02d'%(i+1),'fringe',lambda p,i,t:np.array([p[0]*.8, max(0,p[1]-1.56)*2, .10]))
# Major side curtain on each side. Carry around temple, pass in front of ear, source body front ends.
# Width directed along azimuth side→front explicitly, not tube. Distinct left/right visible sweep.
for s,a,b in [(-1,-105,-72),(1,72,105)]:
 A,B=crown_at(a),crown_at(b);start=.5*(A[-1]+B[-1]);w0=B[-1]-A[-1]
 ts=np.array([.46,.51,.58,.66,.74,.82,.90,.96,1.])
 yy=[1.556,1.528,1.487,1.421,1.355,1.290,1.226,1.181,1.153 if s<0 else 1.177]
 xx=[.092,.097,.091,.094,.102,.107,.095,.079,.067]
 zz=[.007,.026,.052,.070,.082,.096,.111,.116,.111]
 width=[.046,.038,.033,.030,.030,.028,.022,.012,0]
 L=[];RR=[]
 for i,t in enumerate(ts):
  mid=np.array([s*xx[i],yy[i],zz[i]])
  # Rotate side width gradually toward frontal X, retain ordered rail orientation from proximal scalp.
  v=np.array([1,0,-.60 if s>0 else .60]);v=norm(v)
  if np.dot(v,w0)<0:v=-v
  v=norm(sm(norm(w0),v,min(1,(i+1)/4)))
  a0=mid-.5*width[i]*v;b0=mid+.5*width[i]*v
  if i>=2:
   shifts=[]
   for u0 in np.linspace(0,1,9):
    p=a0+(b0-a0)*u0;z=depth(p[0],p[1],1)
    if z is not None:shifts.append(z+.010-p[2])
   dz=max(0,max(shifts))if shifts else 0;a0[2]+=dz;b0[2]+=dz
  if i==0:
   a0=sm(A[-1],a0,.87);b0=sm(B[-1],b0,.87)
  if t==1:a0=b0=mid.copy();z=depth(mid[0],mid[1],1);a0[2]=max(a0[2],(z+.009)if z is not None else a0[2])
  L.append(a0);RR.append(b0)
 finish_rail(A,B,L,RR,ts,'Hair.TempleCurtain.'+('L'if s>0 else 'R'),'longSide',lambda p,i,t:np.array([s*.85*max(0,1-1.8*max(0,t-.4)),max(0,p[1]-1.60)*3,.75]))
# Six actual broad rear leaves. Source f138 visible continuous broad rear silhouette; f608 long full-body end above belt.
# Common named lower rails derived from rear width and actual coat collar/back envelope. Separate only near tapered tips.
rear_bounds=[105,129,153,177,201,225,255]
rear_tip_x=[.113,.075,.028,-.024,-.073,-.110]
rear_tip_y=[1.114,1.076,1.035,1.045,1.085,1.112]
# Actual host envelope uniformly behind the complete relevant body+coat band, including interior of each broad sheet.
# Prior source width (unambiguous rear outline) broadened after shoulders, then separate tapered tips.
rear_rows=np.array([1.55,1.525,1.500,1.475,1.450,1.421,1.390,1.345,1.295,1.245,1.195,1.160])
target_width=np.array([.082,.085,.09,.099,.104,.108,.112,.114,.113,.114,.112,.110])
prior_depth=np.array([-.080,-.092,-.108,-.122,-.126,-.132,-.136,-.148,-.149,-.150,-.140,-.135])
depthenv=[]
for y,w,z in zip(rear_rows,target_width,prior_depth):
 if y>=1.500:depthenv.append(z);continue
 vals=[depth(x,y,-1)for x in np.linspace(-w,w,25)];vals=[d for d in vals if d is not None]
 # actual collar requires clearance; avoid local per-rail depth steps. Use one coherent layer envelope and explicit margin.
 depthenv.append(min(z,(min(vals)-.014)if vals else z))
depthenv=np.asarray(depthenv)
# smooth envelope bounded behind the measured support. Lower max averaging only broadens where a physical witness exists.
for j in range(3,len(depthenv)-1):depthenv[j]=min(depthenv[j], .25*depthenv[j-1]+.5*depthenv[j]+.25*depthenv[j+1])
rear_ts=np.array([.44,.48,.52,.56,.60,.64,.68,.72,.76,.80,.84,.88])
rear_shared={}
for k,phi in enumerate(rear_bounds):
 arr=[];fraction=1-2*k/(len(rear_bounds)-1)
 for j,(y,w,z)in enumerate(zip(rear_rows,target_width,depthenv)):
  if j<=2:p=host_rail(y,phi,.009)
  else:
   start=arr[2];t=sm(0.,1.,min(1,(j-2)/3))
   tar=np.array([fraction*w,y,z+.015*(abs(fraction)**1.6)]) # gentle rear curvature, not a flat curtain
   p=(1-t)*np.array([start[0],y,start[2]])+t*tar
   # Actual profile source support. Keep uniformly rearward using band envelope; no abrupt section-by-section saw.
   p[2]=min(p[2],(1-t)*start[2]+t*z+.009*abs(fraction))
  arr.append(p)
 rear_shared[phi]=np.asarray(arr)
for i,(a,b)in enumerate(zip(rear_bounds[:-1],rear_bounds[1:])):
 A,B=crown_at(a),crown_at(b);L=list(rear_shared[a]);RR=list(rear_shared[b]);lastA,lastB=L[-1],RR[-1]
 tip=np.array([rear_tip_x[i],rear_tip_y[i],-.145+.015*abs(i-2.5)/2.5])
 # Each lower tip independently curves and tapers; source actual tip fan, same no-roll thickness.
 ts=np.r_[rear_ts,[.91,.945,.975,1.]]
 for k,t in enumerate(ts[-4:]):
  r=(t-.88)/.12;c=.5*(lastA+lastB);mid=sm(c,tip,r);mid[1]=c[1]*(1-r)+tip[1]*r
  mid[0]+=.008*np.sin(np.pi*r)*np.sign(tip[0]);w=norm(lastB-lastA)*np.linalg.norm(lastB-lastA)*.5*(1-r**1.7)
  a0=mid-w;b0=mid+w
  if t==1:a0=b0=tip.copy()
  L.append(a0);RR.append(b0)
 phi=(a+b)*.5*np.pi/180
 finish_rail(A,B,L,RR,ts,'Hair.RearLeaf.%02d'%(i+1),'rear',lambda p,i0,t:np.array([np.sin(phi)*max(.14,1-2.1*max(0,t-.4)),max(0,p[1]-1.60)*3,np.cos(phi)-.36]),blue=(i in [0,5]))
 spec[-1]['sharedCrownSourceBoundary']=True;spec[-1]['sharedRearRows']=20 # 8 crown + 12 common rear; all must keep
# two genuine exposed blue underlayers from source front pixels x230..310 and x410..490; shorter crown-independent leaves
for s in [-1,1]:
 tt=np.array([0,.12,.25,.38,.51,.64,.76,.88,1.])
 yy=np.array([1.50,1.48,1.46,1.435,1.411,1.382,1.354,1.327,1.306])
 xx=np.array([.084,.081,.072,.061,.063,.079,.093,.106,.117])*s
 zz=np.array([-.056,-.047,-.037,-.024,-.014,-.024,-.040,-.047,-.052])
 widths=np.array([0,.015,.022,.030,.037,.039,.032,.018,0])
 A=[];B=[]
 for j,(x,y,z,w)in enumerate(zip(xx,yy,zz,widths)):
  # physical skin/neck at center: blue sheets visible under long side lock, away from body outer surface.
  # From neck/shoulder above to side of chest with true forward clearance.
  axis=np.array([1,0,0.25*s]);axis=norm(axis)
  l=np.array([x,y,z])-axis*w/2;r=np.array([x,y,z])+axis*w/2
  if y<1.39:
   zs=[depth(q[0],q[1],-1)for q in [l,r]];zs=[x for x in zs if x is not None]
   if zs:
    delta=max(0,max(l[2],r[2])-min(zs)+.007);l[2]-=delta;r[2]-=delta
  elif y>=1.46:
   sx=host_rail(y,s*105,.003)[0]if y>=1.48 else s*.070
   delta=max(0,abs(sx)+.001-min(abs(l[0]),abs(r[0])));l[0]+=s*delta;r[0]+=s*delta
  A.append(l);B.append(r)
 # exact common tip
 B[-1]=A[-1].copy()
 name='Hair.BlueInner.'+('L'if s>0 else'R');w=np.linalg.norm(np.asarray(A)-B,axis=1)
 rails[name+'.left']=[[float(t),p.tolist(),'inferred']for t,p in zip(tt,A)]
 rails[name+'.right']=[[float(t),p.tolist(),'inferred']for t,p in zip(tt,B)]
 spec.append(dict(name=name,kind='under',left=name+'.left',right=name+'.right',stations=tt.tolist(),frontHeight=[[float(t),float(min(x*.08,.0025))]for t,x in zip(tt,w)],backDepth=[[float(t),float(min(x*.03,.0011))]for t,x in zip(tt,w)],outwardHint=[[float(t),[0.2*s,0,1.]]for t in tt],centerline=(.5*(np.asarray(A)+B)).tolist(),widths=w.tolist(),underblue=True,sharedCrownSourceBoundary=False))
data={'rearHostDepthEnvelope_m':depthenv.tolist(),'rearSharedRails':{str(k):v.tolist()for k,v in rear_shared.items()},'source':'real AI source head f0/89/138 and full-body f480/544/608; 3-D inferred from actual adapted carrier and role garment host, not measured native truth','sourceCoverage':{'head':[0,45,89,138,182,209],'body':[480,544,608,656],'frontBangsTipPx':tips,'rearTipY_m':rear_tip_y},'crownY':crown_y,'crownT':ct.tolist(),'namedCrownRails':{k:[p.tolist()for p in v]for k,v in r0.items()},'rails':rails,'pieces':spec,'timeSeconds':time.monotonic()-START}
(D/'stage/hair-guides.json').write_text(json.dumps(data,indent=2));print('pieces',len(spec),'stations',[(q['name'],len(q['stations']))for q in spec],'tool runtime',data['timeSeconds'])
