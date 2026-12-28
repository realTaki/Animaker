#!/usr/bin/env python3
"""Independent Pilot authoring from actual design proportions; base face cut + tapered lock packets."""
from pathlib import Path
import numpy as np, json,sys,struct,hashlib,math,time,collections
from scipy.interpolate import PchipInterpolator,LinearNDInterpolator
D=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1])
sys.path.insert(0,str(ROOT/'base/fit'))
from face_openings import Sheet,cut,closed_curve,lens,band,within
C=json.loads((D/'authoring.json').read_text());H=C['scale_m']['head_height'];YTOP=C['scale_m']['bare_crown']
START=time.monotonic();M=[]; bones=[];names={};timings={}
def srgb(hex):
 if isinstance(hex,str):a=np.array([int(hex[i:i+2],16)/255 for i in (1,3,5)])
 else:a=np.asarray(hex,float)
 return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def mix(a,b,t):return np.asarray(a)*(1-t)+np.asarray(b)*t
def norm(a):return a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-30)
def bn(name,position,parent=None):
 names[name]=len(bones);bones.append({'name':name,'p':np.array(position,float),'parent':None if parent is None else names[parent]});return name
def skeleton():
 bn('Root',[0,0,0]);bn('Hips',[0,.944,0],'Root');bn('Spine',[0,1.095,0],'Hips');bn('Chest',[0,1.292,0],'Spine');bn('Neck',[0,1.392,0],'Chest');bn('Head',[0,1.451,0],'Neck')
 for side,suf in [(-1,'L'),(1,'R')]:
  bn('Shoulder.'+suf,[side*.131,1.355,0],'Chest');bn('UpperArm.'+suf,[side*.151,1.339,0],'Shoulder.'+suf);bn('Forearm.'+suf,[side*.234,1.117,.006],'UpperArm.'+suf);bn('Hand.'+suf,[side*.331,.900,.015],'Forearm.'+suf)
  bn('Thigh.'+suf,[side*.063,.920,0],'Hips');bn('Shin.'+suf,[side*.069,.530,.012],'Thigh.'+suf);bn('Foot.'+suf,[side*.068,.116,0],'Shin.'+suf);bn('Toe.'+suf,[side*.068,.045,.075],'Foot.'+suf)
  bn('Hair.'+suf,[side*.070,1.433,-.065],'Head');bn('HairTip.'+suf,[side*.09,1.225,-.095],'Hair.'+suf);bn('Coat.'+suf,[side*.10,.976,-.063],'Hips')
 bn('Jaw',[0,1.454,.002],'Head')
skeleton()
def fixed(p,bone):
 J=np.zeros((len(p),4),np.uint16);W=np.zeros((len(p),4),np.float32);J[:,0]=names[bone];W[:,0]=1;return J,W
def chain(p,bs,positions=None):
 # continuous nearest segment interpolation in bind world; shared stable weight slots.
 p=np.asarray(p);a=np.array([bones[names[b]]['p']for b in bs]if positions is None else positions,float)
 delta=a[1:]-a[:-1];t=((p[:,None]-a[:-1])*delta).sum(2)/(delta*delta).sum(1)[None,:];t=np.clip(t,0,1);q=a[:-1]+t[...,None]*delta;idx=np.argmin(np.linalg.norm(p[:,None]-q,axis=2),axis=1);tt=t[np.arange(len(p)),idx];ss=tt*tt*(3-2*tt)
 J=np.zeros((len(p),4),np.uint16);W=np.zeros((len(p),4),np.float32);J[:,0]=np.array([names[bs[i]]for i in idx]);J[:,1]=np.array([names[bs[i+1]]for i in idx]);W[:,0]=1-ss;W[:,1]=ss;return J,W
def triang(nrows,n,closed=True):
 a=np.arange(nrows*n).reshape(nrows,n);f=[]
 for i in range(nrows-1):
  for j in range(n if closed else n-1):
   k=(j+1)%n;f.extend([[a[i,j],a[i+1,j],a[i+1,k]],[a[i,j],a[i+1,k],a[i,k]]])
 return np.array(f,int)
def normals(P,F):
 x=P[F];f=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);n=np.zeros_like(P)
 for i in range(3):np.add.at(n,F[:,i],f)
 return norm(n)
def vol(P,F):return np.einsum('ij,ij->',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]]))/6
def add(name,P,F,color,bone='Head',uv=None,unlit=False,closed=False,orient=None,weights=None,morph=None,part='detail',double=False):
 P=np.asarray(P,np.float32);F=np.asarray(F,int).reshape(-1,3)
 assert np.isfinite(P).all()and len(P)>0 and F.min()>=0 and F.max()<len(P),(name,P.shape)
 # Remove only actual degenerate tessellation faces; compact unused vertices. Keep UV seam copies if needed.
 area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)
 F=F[area>1e-11];assert len(F),(name,'empty')
 if closed:F=orient_connected(P,F)
 if orient is not None:
  q=P[F];fn=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
  if np.sum(fn@np.array(orient))<0:F=F[:,::-1]
 used=np.unique(F);mp=np.full(len(P),-1,int);mp[used]=np.arange(len(used));F=mp[F]
 col=srgb(color) if isinstance(color,str) else np.asarray(color,float)
 if col.shape==(3,):col=np.broadcast_to(col,(len(P),3))
 assert col.shape==(len(P),3),(name,col.shape)
 if uv is None:
  uv=np.stack([np.arctan2(P[:,0],P[:,2])/(2*np.pi)+.5,(P[:,1]-P[:,1].min())/max(np.ptp(P[:,1]),.001)],1)
 N=normals(P,F if len(used)==len(P) else np.array(used)[F]) if False else None
 # Welding normal computation only for exact physical identical positions; retain actual UV/semantic mesh vertices.
 PP=P[used];U=np.asarray(uv,np.float32)[used];CC=np.asarray(col,np.float32)[used]
 wp,iv=np.unique(PP,axis=0,return_inverse=True);iv=iv.reshape(-1);wn=normals(wp.astype(float),iv[F]);N=wn[iv].astype(np.float32)
 if weights is None:
  if isinstance(bone,(list,tuple)):J,W=chain(PP,bone)
  else:J,W=fixed(PP,bone)
 else:J,W=weights[0][used],weights[1][used]
 mm={}
 if morph:
  for key,a in morph.items():mm[key]=np.asarray(a,np.float32)[used]
 M.append({'name':name,'P':PP,'F':F.astype(np.uint32),'N':N,'UV':U,'C':CC,'J':J,'W':W,'part':part,'closed':closed,'unlit':unlit,'double':double,'morph':mm})
 return M[-1]
def closedcaps(P,F,n):
 P=np.asarray(P);nrows=len(P)//n;ids=[len(P),len(P)+1];p=np.vstack([P,P[:n].mean(0),P[-n:].mean(0)])
 f=list(F)
 for j in range(n):k=(j+1)%n;f.append([ids[0],j,k]);f.append([ids[1],(nrows-1)*n+k,(nrows-1)*n+j])
 return p,np.array(f)
def rows_mesh(name,rows,n,color,bone='Hips',closed=True,cap=True,part='body',unlit=False):
 # rows are [y,x-center,z-center,x radius,z-front radius,z-back radius]; all independent author measurements.
 th=np.arange(n)*2*np.pi/n;ss=np.sin(th);co=np.cos(th);P=[]
 for y,x,z,a,f,b in rows:P.append(np.c_[x+a*ss,np.full(n,y),z+np.where(co>=0,f,b)*co])
 P=np.vstack(P);F=triang(len(rows),n)
 U=np.c_[np.tile(np.arange(n)/n,len(rows)),np.repeat(np.linspace(0,1,len(rows)),n)]
 if closed and cap:P,F=closedcaps(P,F,n);U=np.vstack([U,[.5,0],[.5,1]])
 return add(name,P,F,color,bone,uv=U,closed=closed,unlit=unlit,part=part)
def tube(name,points,radii,color,bone,n=12,part='details',unlit=False):
 # Perpendicular cross sections on the ordered centerline. Constant initial orientation transported by minimal projection.
 p=np.asarray(points,float);t=norm(np.gradient(p,axis=0));axis=np.array([0,0,1.])
 if abs(t[0]@axis)>.9:axis=np.array([1.,0,0])
 side=norm(np.cross(t[0],axis));P=[]
 th=np.arange(n)*2*np.pi/n
 for i,(q,v,rr)in enumerate(zip(p,t,radii)):
  side=norm(side-v*(side@v));front=norm(np.cross(v,side));a,b=(rr,rr)if np.isscalar(rr)else rr;P.append(q+side[None]*a*np.cos(th)[:,None]+front[None]*b*np.sin(th)[:,None])
 P=np.vstack(P);F=triang(len(p),n);U=np.c_[np.tile(np.arange(n)/n,len(p)),np.repeat(np.linspace(0,1,len(p)),n)]
 P,F=closedcaps(P,F,n);U=np.vstack([U,[.5,0],[.5,1]])
 return add(name,P,F,color,bone,uv=U,closed=True,part=part,unlit=unlit)
def ellipsoid(name,center,rad,color,bone='Head',segments=16,rings=8,part='detail',unlit=False):
 p=[];th=np.arange(segments)*2*np.pi/segments
 for a in np.linspace(0,np.pi,rings+2)[1:-1]:
  p.append(np.c_[np.sin(a)*np.cos(th),np.full(segments,np.cos(a)),np.sin(a)*np.sin(th)])
 p=np.vstack(p);f=triang(rings,segments);# top/bottom exact poles
 n=len(p);p=np.vstack([p,[0,1,0],[0,-1,0]])
 for j in range(segments):k=(j+1)%segments;f=np.vstack([f,[n,j,k],[n+1,(rings-1)*segments+k,(rings-1)*segments+j]])
 p=p*np.array(rad)+center
 return add(name,p,f,color,bone,closed=True,part=part,unlit=unlit)
def facegrid():
 t=np.array(C['head']['width']);width=PchipInterpolator(t[:,0],t[:,1])
 def ip(k):q=np.array(C['head'][k]);return PchipInterpolator(q[:,0],q[:,1])
 front=ip('front_base');back=ip('back');nose=ip('nose_peak')
 def evaluate(y,th):
  w=width(y);x=w*np.sin(th);co=np.cos(th);side=(front(y)+back(y))*.22-.006
  # Flatten the anime ocular/cheek surface while retaining full solid depth.
  power=np.where(y<.83,.65,.65+2.4*np.clip((y-.83)/.17,0,1)**2)
  z=side+(front(y)-side)*np.maximum(co,0)**power+(back(y)-side)*np.maximum(-co,0)**.9
  z+=nose(y)*np.exp(-.5*(x/.064)**2)*np.maximum(co,0)**3
  return np.stack([x,y,z],-1)
 # Native uniform chart allows robust official face-opening inverse and real semantic rings.
 yy,tt=np.meshgrid(np.linspace(0,1.21,43),np.arange(64)*2*np.pi/64,indexing='ij')
 g=evaluate(yy,tt);g[0,:,0]=0;g[0,:,2]=front(0)
 return g,evaluate
def world(q):
 q=np.asarray(q);return np.stack([q[:,0]*H,YTOP-q[:,1]*H,q[:,2]*H],1)
def face():
 skin='#f5d3c4';g,evalf=facegrid();sheet=Sheet(g);origin=np.array([239,29]);scale=301.
 lines={k:closed_curve((np.array(C['head'][k+'_eye_trace_px'])-origin)/scale,32,loose=0)for k in ['left','right']}
 lines['mouth']=lens((np.array(C['head']['mouth_trace_px'])-origin)/scale,.003,24)
 # Use the measured base cutter and two editable loops; actual projected positions.
 place,old,new,rings=cut(sheet,lines,loops=(.007,.015),height=1.)
 P=sheet.at(place);P[:g.shape[0]*g.shape[1]]=g.reshape(-1,3);F=np.vstack([old,new])
 # Orient whole front convention after conversion; all mesh topology remains.
 pw=world(P)
 ztri=pw[F];aa=np.cross(ztri[:,1]-ztri[:,0],ztri[:,2]-ztri[:,0])
 if (aa*(ztri.mean(1)-pw.mean(0))).sum()<0:F=F[:,::-1]
 allP=[pw];allF=[F];col=np.broadcast_to(srgb(skin),(len(pw),3)).copy();cols=[col];N0=len(pw)
 # Source-conditioned gentle underjaw pigment, not an arbitrary relief.
 h=P[:,1];front=P[:,2];shade=np.clip((h-.91)/.09,0,1)*np.clip((.265-front)/.22,0,1);shade*=.7
 col[:]=mix(srgb(skin),srgb('#c49082'),shade[:,None])
 # Cheek/lid skin warm tint very subtle, preserve physical contour.
 warm=np.exp(-((np.abs(P[:,0])-.205)/.065)**2-((h-.70)/.07)**2)*np.clip(front/.35,0,1)*.19
 col[:]=mix(col,srgb('#e5ab9f'),warm[:,None])
 side_shade=np.clip((np.abs(P[:,0])-.16)/.22,0,1)*np.clip((.32-P[:,2])/.22,0,1)*.19
 col[:]=mix(col,srgb('#c9908a'),side_shade[:,None])
 eye_records={}
 for k,line in lines.items():
  ring=np.asarray(rings[k][0]);outer=pw[ring];m=len(ring)
  # Inward lid/inner lip wall follows actual boundary; add shared ring.
  inset=outer.copy();inset[:,2]-=(.010 if k!='mouth'else .009)*H
  center=outer.mean(0);inset[:,0]=center[0]+(outer[:,0]-center[0])*.99
  inn=np.arange(N0,N0+m);ff=np.array(band(ring,inn));allP.append(inset);allF.append(ff);cols.append(np.broadcast_to(srgb('#d99c91' if k!='mouth'else '#935c60'),(m,3)).copy())
  # Orient new wall opposite existing shared ring directed edge.
  def direction(f,a,b):return any(((np.roll(f,-j,axis=1)[:,:2]==[a,b]).all(1)).any()for j in range(3))
  if direction(F,ring[0],ring[1])==direction(ff,ring[0],ring[1]):allF[-1]=ff[:,::-1]
  N0+=m
  if k=='mouth':
   # Dark closed concave pocket physically continuous with lip ring.
   rim=inset.copy();r2=center+(rim-center)*1.35;r2[:,2]-=.035*H;r3=center[None,:]+(rim-center)*.75;r3[:,2]-=.073*H
   id2=np.arange(N0,N0+m);id3=np.arange(N0+m,N0+2*m);pole=N0+2*m;allP.extend([r2,r3,r3.mean(0)[None,:]]);cols.extend([np.tile(srgb('#783c47'),(m,1)),np.tile(srgb('#4c2633'),(m,1)),srgb('#45232b')[None,:]])
   fn=np.vstack([band(inn,id2),band(id2,id3),[(id3[i],pole,id3[(i+1)%m])for i in range(m)]])
   if direction(allF[-1],inn[0],inn[1])==direction(fn,inn[0],inn[1]):fn=fn[:,::-1]
   allF.append(fn);N0+=2*m+1
   mouth_record=(center,outer)
  else:eye_records[k]=(ring,inset,line)
 # close neck cut and weld exact crown; actual intentional eye openings remain.
 rr=np.arange((g.shape[0]-1)*g.shape[1],g.shape[0]*g.shape[1]);p0=pw[rr].mean(0);allP.append(p0[None,:]);cols.append(srgb('#c49082')[None,:]);ff=np.array([[N0,rr[i],rr[(i+1)%len(rr)]]for i in range(len(rr))]);tr=np.array([p0,pw[rr[0]],pw[rr[1]]]);iflip=(np.cross(tr[1]-tr[0],tr[2]-tr[0])[1]>0)
 if iflip:ff=ff[:,::-1]
 allF.append(ff)
 PP=np.vstack(allP);FF=np.vstack(allF);colors=np.vstack(cols)
 # Exact physical welding at crown and any seam, with same per-vertex color mean.
 wp,ix,iv=np.unique(PP.astype(np.float32),axis=0,return_index=True,return_inverse=True);iv=iv.reshape(-1);FF=iv[FF];CC=colors[ix]
 good=(FF[:,0]!=FF[:,1])&(FF[:,1]!=FF[:,2])&(FF[:,2]!=FF[:,0]);FF=FF[good]
 # True head carries upper skull and neck in one component and actual eye/inner mouth opening topology.
 add('Head skin · true eyelid openings and oral pocket',wp,FF,CC,['Neck','Head'],unlit=True,closed=False,part='head')
 # map skin surface projected coordinates to world (from exact analytic chart) for pigment strips.
 def surface(xy):
  xy=np.asarray(xy);sp=sheet.find(xy)
  if not np.isfinite(sp).all():raise ValueError('outside source-defined face chart')
  return world(sheet.at(sp))
 def stroke(name,coords,widths,color,zoff=.00055):
  line=(np.array(coords)-origin)/scale
  t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))];t/=t[-1];s=np.linspace(0,1,24)
  q=np.stack([PchipInterpolator(t,line[:,i])(s)for i in range(2)],1)
  tangent=norm(np.gradient(q,axis=0));perp=np.stack([-tangent[:,1],tangent[:,0]],1)
  w=np.interp(s,np.linspace(0,1,len(widths)),widths)/scale
  pts=np.stack([q-perp*w[:,None]/2,q+perp*w[:,None]/2],1).reshape(-1,2);P0=surface(pts);P0[:,2]+=zoff
  f=triang(len(s),2,False);add(name,P0,f,color,'Head',unlit=True,orient=[0,0,1],part='head',double=True)
 for k,(_,rim,line)in eye_records.items():
  middle=line.mean(0);m=len(line);pp=[];radial=[1,.83,.66,.48,.28,.12];rim_xy=lines[k];in_z=rim[:,2].mean()
  for s in radial:
   xy=middle+(rim_xy-middle)*s
   x=surface(xy);x[:,2]-=H*(.010-.004*(1-s*s));pp.append(x)
  pp[0]=rim
  cen=surface(middle[None,:]);cen[:,2]-=.006*H
  peye=np.vstack(pp+[cen]);f=triang(len(radial),m)
  ix=len(peye)-1;f=np.vstack([f,[[ix,(len(radial)-1)*m+i,(len(radial)-1)*m+(i+1)%m]for i in range(m)]])
  # Closed posterior optic behind actual lid boundary.
  bm=rim.mean(0);bm[2]-=.025*H;ib=len(peye);peye=np.vstack([peye,bm]);f=np.vstack([f,[[ib,(i+1)%m,i]for i in range(m)]])
  # Orient consistent as closed lens; actual contact at exact lid boundary is intentional.
  scl=add(k+' spherical aperture sclera',peye,f,'#f1f5fb','Head',closed=True,unlit=True,part='eyes')
  frontP=np.vstack(pp+[cen]);interp=LinearNDInterpolator(frontP[:,:2],frontP[:,2])
  cx,cy=(187,203)if k=='left'else(291,203);center=np.array([(cx-origin[0])/scale,(cy-origin[1])/scale]);angles=np.linspace(0,2*np.pi,36,endpoint=False)
  def disc(label,c,rx,ry,depth,palette,steps=5):
   dx=np.stack([rx*np.cos(angles),ry*np.sin(angles)],1)/scale
   center0=(np.array(c)-origin)/scale
   # clip each radius to actual observed aperture with tiny inward margin.
   xy=[]
   for d in dx:
    t=1.
    while not within(line,(center0+t*d)[None,:])[0] and t>.12:t*=.94
    xy.append(center0+t*d*.98)
   xy=np.array(xy);P0=[];colors=[]
   for st in np.linspace(1,.16,steps):
    u=center0+(xy-center0)*st;p=world(np.c_[u,np.zeros(len(u))]);p[:,2]=interp(p[:,:2])+depth
    if not np.isfinite(p).all():raise ValueError(label+' outside optic')
    P0.append(p);colors.append(np.array([palette(st,theta)for theta in angles]))
   p=world(np.r_[center0,0][None,:]);p[:,2]=interp(p[:,:2])+depth;P0.append(p);colors.append(np.array([palette(0,0)]))
   pf=np.vstack(P0);ff=triang(steps,len(angles));idx=len(pf)-1;ff=np.vstack([ff,[[idx,(steps-1)*len(angles)+(i+1)%len(angles),(steps-1)*len(angles)+i]for i in range(len(angles))]])
   return add(label,pf,ff,np.vstack(colors),'Head',orient=[0,0,1],unlit=True,part='eyes',double=True)
  def iris_col(r,a):
   inner=srgb('#285b9f');bright=srgb('#83c9f2');edge=srgb('#183451')
   c=mix(inner,bright,np.clip((np.sin(a)+.5)*.64,0,1));return mix(c,edge,np.clip((r-.85)/.15,0,1))
  disc(k+' separate blue iris',(cx,cy),13,15,.00040,iris_col,6)
  disc(k+' separate pupil',(cx+1,cy-2),5.1,7.8,.00085,lambda r,a:srgb('#111c36'),3)
  disc(k+' upper eye glint',(cx-4,cy-7),3.7,3.6,.0011,lambda r,a:srgb('#f9fbff'),2)
  disc(k+' lower eye glint',(cx+6,cy+7),2.0,2.0,.00115,lambda r,a:srgb('#d5eeff'),2)
  if k=='left':
   stroke('Left upper physical lash',[ [142,190],[151,189],[162,186],[176,186],[190,190],[204,198] ],[.2,6,8,5,1.3], '#202231')
   stroke('Left outer lash wing',[[145,191],[149,197],[154,200]], [.4,4.0,.6], '#202231')
   stroke('Left lower lid line',[[155,203],[164,214],[178,218],[191,212],[203,201]],[.2,1.1,1.6,.8,.2],'#6f5058')
  else:
   stroke('Right upper physical lash',[[335,189],[326,190],[314,186],[299,186],[284,190],[272,198]],[.2,6,8,5,1.3],'#202231')
   stroke('Right outer lash wing',[[333,190],[328,196],[323,200]],[.4,4,.6],'#202231')
   stroke('Right lower lid line',[[325,203],[314,214],[302,218],[289,212],[275,201]],[.2,1.1,1.6,.8,.2],'#6f5058')
 stroke('Left expressive brow',[[150,169],[166,168],[184,170],[201,174],[215,179]],[.2,2.2,4.0,4.4,1.2],'#394459')
 stroke('Right expressive brow',[[328,169],[312,168],[294,170],[277,174],[262,179]],[.2,2.2,4,4.4,1.2],'#394459')
 stroke('Nose subtle contour',[[240,240],[238.8,246],[239.6,252]],[.2,2,.3],'#d39a90',.0003)
 # Tiny lower lip shade adjacent to actual native slit. Physical cavity already carries dark interior; no painted duplicate.
 stroke('Lower lip tint',[[230,286],[239,287],[249,285]],[.15,1.0,.15],'#d09f95',.00035)
 # Separate actual hidden oral modules; closed neutral source does not provide tooth shape.
 mc,outer=mouth_record
 rows=[(mc[1]+.004,mc[0],mc[2]-.027,.010,.003,.003),(mc[1]+.001,mc[0],mc[2]-.027,.009,.003,.003)]
 rows_mesh('Upper teeth compact neutral module',rows,10,'#f3e8da','Head',part='oral',unlit=True)
 ellipsoid('Lower teeth compact neutral module',mc+[0,-.004,-.026],[.009,.002,.003],'#eee4da','Jaw',10,4,'oral',True)
 ellipsoid('Tongue neutral hidden module',mc+[0,-.006,-.029],[.008,.0025,.004],'#a85e66','Jaw',12,4,'oral',True)
 # Authored ear helix/concha three rings attached to actual temple, front thin and side visible.
 for side,suf in [(-1,'L'),(1,'R')]:
  th=np.linspace(0,2*np.pi,24,endpoint=False);coords=[];cc=[]
  for j,(factor,outward,clr) in enumerate([(1,.007,'#ecc3b3'),(.80,.014,'#e4b1a1'),(.51,.007,'#d49a8b'),(.20,.009,'#e0aa9b')]):
   yy=.648+.114*np.cos(th)*factor+.008*(1-factor);zz=.002+.076*np.sin(th)*factor+.019*(1-factor)+.011*np.cos(th)*factor
   xx=side*(.339+(.045+.012*np.cos(th))*(1-.45*np.sin(th))*factor+outward)
   coords.append(world(np.c_[xx,yy,zz]));cc.append(np.tile(srgb(clr),(24,1)))
  e=np.vstack(coords);f=triang(4,24);frontc=world(np.array([[side*.358,.648,.002]]))[0];backc=world(np.array([[side*.276,.648,-.002]]))[0];j0=len(e);e=np.vstack([e,frontc,backc]);cc=np.vstack(cc+[srgb('#d39b90')[None,:],srgb('#e6b6a4')[None,:]])
  for i in range(24):k=(i+1)%24;f=np.vstack([f,[j0,72+i,72+k],[j0+1,k,i]])
  add('Ear '+suf+' · helix/concha',e,f,cc,'Head',closed=True,unlit=True,part='head')
 timings['head_s']=time.monotonic()-START
 return lines,g

def hair():
 t=time.monotonic();z=json.loads((D/'hair-meshes.json').read_text());assert not z['errors']
 for lock in z['locks']:
  P=np.array(lock['P']).reshape(-1,3);uv=np.array(lock['UV']).reshape(-1,2);base=srgb(lock['color'])
  u=uv[:,1];v=uv[:,0];# physically sculpted crescent locks with quiet directional pigment bands.
  bands=np.exp(-((P[:,1]-1.600-.009*np.sin(v*6.28))/.014)**2)*.20+np.exp(-((P[:,1]-1.275-.013*np.sin(P[:,0]*40))/.018)**2)*.13
  lateral=(.78+.22*np.sin(np.clip(v*1.35,0,1)*np.pi))[:,None]
  colors=mix(base*lateral,srgb('#526184' if not lock['inner'] else '#638ce1'),bands[:,None])
  side='L'if P[:,0].mean()<0 else'R'
  bs=['Head','Hair.'+side,'HairTip.'+side]
  w=chain(P,bs,positions=[[0,1.59,0],[0,1.43,0],[0,1.19,0]])
  add(lock['name'],P,np.asarray(lock['F']).reshape(-1,3),colors,uv=uv,weights=w,closed=True,unlit=True,part='hair')
 timings['hair_s']=time.monotonic()-t

def pants():
 t=time.monotonic();n=32;th=np.arange(n)*2*np.pi/n;rr=[(1.001,.113,.052,.058),(.972,.127,.062,.065),(.941,.132,.071,.069),(.918,.133,.070,.067)]
 P=[];F=[]
 for y,w,f,b in rr:P.extend(np.c_[w*np.sin(th),np.full(n,y),np.where(np.cos(th)>=0,f,b)*np.cos(th)])
 F.extend(triang(len(rr),n).tolist());cap=len(P);P.append([0,rr[0][0],0]);F.extend([[cap,i,(i+1)%n]for i in range(n)])
 last=(len(rr)-1)*n
 # One continuous pelvis bifurcation: shared seven interior crotch points connect the two hip half loops.
 crot=[]
 for u in np.linspace(0,1,9)[1:-1]:
  crot.append(len(P));P.append([0,.868+.05*(2*u-1)**2,-rr[-1][3]*(1-u)+rr[-1][2]*u])
 for side,suf in [(1,'R'),(-1,'L')]:
  if side>0:root=[last+i for i in range(17)]+crot;ang=np.r_[np.linspace(0,np.pi,17),np.linspace(np.pi,2*np.pi,9)[1:-1]]
  else:root=[last+i%n for i in range(16,33)]+crot[::-1];ang=np.r_[np.linspace(np.pi,2*np.pi,17),np.linspace(2*np.pi,3*np.pi,9)[1:-1]]
  old=np.array(root);N=len(old)
  leg=[(.860,.068,.059,.061,.055),(.805,.070,.058,.055,.053),(.710,.071,.053,.052,.048),(.620,.070,.044,.051,.046),(.560,.070,.038,.048,.043),(.517,.070,.041,.045,.044),(.465,.068,.046,.044,.050),(.403,.069,.047,.041,.048),(.350,.068,.040,.035,.042),(.220,.068,.032,.029,.034),(.142,.068,.028,.027,.030)]
  for y,cx,rx,rzf,rzb in leg:
   st=len(P);ring=st+np.arange(N);p=np.c_[side*cx+rx*np.sin(ang),np.full(N,y),.005+np.where(np.cos(ang)>=0,rzf,rzb)*np.cos(ang)];P.extend(p)
   F.extend(band(old,ring));old=ring
  pole=len(P);P.append([side*.068,.142,.005]);F.extend([[pole,old[(i+1)%N],old[i]]for i in range(N)])
 P=np.array(P);F=np.array(F);# consistent orientation fix using actual adjacency when topology constructed with opposite side loops.
 F=orient_connected(P,F)
 J=np.zeros((len(P),4),np.uint16);W=np.zeros((len(P),4),np.float32)
 for side,suf in [(-1,'L'),(1,'R')]:
  b=(P[:,0]<=0 if side<0 else P[:,0]>0);a,z=chain(P[b],['Hips','Thigh.'+suf,'Shin.'+suf,'Foot.'+suf]);J[b],W[b]=a,z
 colors=np.tile(srgb('#253043'),(len(P),1));shade=np.clip((P[:,2]+.05)/.12,0,1)
 colors=mix(colors,srgb('#374457'),shade[:,None]*.48)
 add('Connected fitted flight trousers · pelvis and two legs',P,F,colors,weights=(J,W),closed=True,part='body')
 timings['pants_s']=time.monotonic()-t
def orient_connected(P,F):
 F=np.asarray(F,int).copy();e=collections.defaultdict(list)
 for i,q in enumerate(F):
  for a,b in zip(q,np.roll(q,-1)):e[tuple(sorted((int(a),int(b))))].append((i,int(a),int(b)))
 adj=collections.defaultdict(list)
 for q in e.values():
  if len(q)==2:
   a,b=q;flip=a[1:]==b[1:];adj[a[0]].append((b[0],flip));adj[b[0]].append((a[0],flip))
 seen={}
 for i in range(len(F)):
  if i in seen:continue
  seen[i]=False;todo=[i]
  while todo:
   a=todo.pop()
   for b,k in adj[a]:
    v=seen[a]^k
    if b not in seen:seen[b]=v;todo.append(b)
    elif seen[b]!=v:raise ValueError('non-orientable topology')
 F[np.array([seen[i]for i in range(len(F))])]=F[np.array([seen[i]for i in range(len(F))])][:,::-1]
 if vol(P,F)<0:F=F[:,::-1]
 return F
def shell_panel(name,S,N,color,bone,thick=.002,part='garment',unlit=False):
 # Curved multi-control surface with two true surfaces and closed rim.
 S=np.asarray(S,float);P=S.reshape(-1,3);F=triang(*S.shape[:2],False)
 u=np.gradient(S,axis=0);v=np.gradient(S,axis=1);nn=norm(np.cross(u,v)).reshape(-1,3)
 Q=P-nn*thick;vcount=len(P);r,c=S.shape[:2]
 ids=np.arange(vcount).reshape(r,c);loop=np.r_[ids[0],ids[1:,-1],ids[-1,-2::-1],ids[-2:0:-1,0]]
 p=np.vstack([P,Q]);f=np.vstack([F,F[:,::-1]+vcount,band(loop,loop+vcount)])
 f=orient_connected(p,f);uv=np.stack(np.meshgrid(np.linspace(0,1,c),np.linspace(0,1,r)),2).reshape(-1,2);uv=np.vstack([uv,uv])
 colors=srgb(color)if isinstance(color,str)else np.asarray(color)
 if colors.shape==(3,):colors=np.broadcast_to(colors,(vcount,3)).copy()
 colors=np.vstack([colors,colors*.68])
 return add(name,p,f,colors,bone,uv=uv,closed=True,part=part,unlit=unlit)
def buttons(name,center,color,bone,scale=.008):
 return ellipsoid(name,center,[scale,scale,.003],color,bone,10,4,'detail')
def glove(s,suf):
 # Low grid real connected palm and fingers via smooth implicit union; author dimensions in local hand frame.
 # Actual source glove length ~.135m, relaxed four fingers and distinct thumb. No copied old geometry.
 origin=np.array([s*.331,.906,.015]);axis=norm(np.array([s*.28,-.95,.03]));side=norm(np.cross(axis,[0,0,1.]));front=norm(np.cross(side,axis))
 # local x across palm, y distal, z thickness. Approximate metrical sdf; no dense generic body mesh.
 def segdist(x,a,b,r0,r1):
  a=np.asarray(a);d=np.asarray(b)-a;t=np.clip(((x-a)*d).sum(-1)/(d*d).sum(),0,1);return np.linalg.norm(x-a-t[...,None]*d,axis=-1)-(r0+(r1-r0)*t)
 def ell(x,c,r):q=(x-c)/r;return (np.linalg.norm(q,axis=-1)-1)*min(r)
 def sm(a,b,k):
  h=np.clip(.5+.5*(b-a)/k,0,1);return b*(1-h)+a*h-k*h*(1-h)
 X,Y,Z=np.meshgrid(np.linspace(-.056,.056,15),np.linspace(-.035,.149,28),np.linspace(-.031,.031,9),indexing='ij')
 pts=np.stack([X,Y,Z],-1);d=ell(pts,np.array([0,.032,0]),np.array([.033,.050,.021]))
 d=sm(d,segdist(pts,[0,-.006,0],[0,.025,0],.021,.024),.007)
 for j,(x,ln) in enumerate(zip([-.023,-.007,.009,.024],[.114,.135,.131,.111])):
  p0=[x,.058,0];p1=[x*.99,.083,-.002];p2=[x*.95,ln-.012,-.006];p3=[x*.93,ln,-.010]
  f=segdist(pts,p0,p1,.0080,.0072);f=sm(f,segdist(pts,p1,p2,.0072,.0055),.003);f=sm(f,segdist(pts,p2,p3,.0055,.0037),.002);d=sm(d,f,.005)
 f=segdist(pts,[-.023,.020,-.002],[-.040,.044,.006],.011,.009);f=sm(f,segdist(pts,[-.040,.044,.006],[-.042,.067,.014],.009,.0065),.004);d=sm(d,f,.007)
 # March tetrahedra only in actual zero-crossing cells; shared interpolation edges produce one closed manifold.
 shp=d.shape;ids=np.arange(d.size).reshape(shp);q=pts.reshape(-1,3);dd=d.ravel()
 off=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
 c=np.stack([ids[o[0]:o[0]+shp[0]-1,o[1]:o[1]+shp[1]-1,o[2]:o[2]+shp[2]-1]for o in off],-1).reshape(-1,8)
 cc=dd[c];c=c[(cc.min(1)<0)&(cc.max(1)>0)]
 tetra=[[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]]
 P=[];F=[];cache={}
 def get(a,b):
  e=tuple(sorted((int(a),int(b))))
  if e not in cache:
   t=dd[a]/(dd[a]-dd[b]);cache[e]=len(P);P.append(q[a]+t*(q[b]-q[a]))
  return cache[e]
 for cell in c:
  for tet in tetra:
   g=cell[tet];i=g[dd[g]<0];o=g[dd[g]>=0]
   if len(i)==0 or len(o)==0:continue
   if len(i)==1:F.append([get(i[0],v)for v in o])
   elif len(o)==1:F.append([get(o[0],v)for v in i])
   else:
    a,b,c0,d0=[get(x,y)for x in i for y in o];F.extend([[a,b,d0],[a,d0,c0]])
 P=np.array(P);P=origin+P[:,0:1]*side+P[:,1:2]*axis+P[:,2:3]*front
 F=orient_connected(P,F)
 add('Connected glove '+suf,P,F,'#252a34','Hand.'+suf,closed=True,part='hand')
 # Dorsal gauntlet softly shaped plate
 ellipsoid('Glove dorsal panel '+suf,origin+axis*.032+front*.012,[.020,.026,.007],'#333d4e','Hand.'+suf,12,5,'hand')
def body():
 t=time.monotonic()
 # torso carries actual navel/waist, visible shoulder and neck. Clothing intentionally covers base.
 torso=[(.945,0,0,.119,.058,.062),(1.005,0,0,.112,.049,.056),(1.05,0,0,.103,.052,.052),(1.10,0,0,.101,.058,.050),(1.162,0,.001,.108,.065,.056),(1.203,0,.001,.117,.082,.062),(1.25,0,.002,.119,.092,.063),(1.30,0,0,.113,.077,.057),(1.34,0,0,.110,.056,.053),(1.367,0,0,.076,.046,.046),(1.397,0,.001,.048,.039,.037),(1.414,0,.001,.040,.032,.033)]
 rows_mesh('Continuous torso · waist shoulder neck',torso,24,'#f5d3c4',['Hips','Spine','Chest','Neck'],part='body',unlit=True)
 # Navel tiny recessed-style pigment, not floating body piece.
 ellipsoid('Navel subtle shadow',[0,1.077,.0555],[.003,.006,.0014],'#d1a18e','Spine',10,4,'body',True)
 top=[(1.167,0,0,.119,.067,.062),(1.20,0,.002,.123,.087,.066),(1.245,0,.003,.123,.101,.068),(1.285,0,0,.118,.088,.065),(1.331,0,0,.111,.066,.059),(1.364,0,0,.077,.051,.049),(1.395,0,0,.049,.045,.041),(1.420,0,0,.048,.036,.036)]
 rows_mesh('Fitted dark high-neck crop top',top,24,'#18202c',['Spine','Chest','Neck'],part='garment')
 band0=[(1.153,0,.002,.119,.069,.063),(1.177,0,.002,.122,.073,.067)]
 rows_mesh('Crop top ribbed underbust band',band0,24,'#303642','Chest',part='garment')
 for j in range(12):
  a=2*np.pi*j/12;P=[.121*np.sin(a),1.165,.003+.071*np.cos(a)];ellipsoid('Underbust stitching %02d'%j,P,[.0025,.011,.0025],'#505767','Chest',8,3)
 for s,suf in [(-1,'L'),(1,'R')]:
  # Bare upper shoulders. They overlap the carrier only where intended clothing conceals.
  tube('Visible shoulder/upper arm '+suf,[[s*.088,1.355,0],[s*.121,1.350,0],[s*.147,1.338,0],[s*.164,1.318,.002],[s*.177,1.291,.003],[s*.190,1.260,.004]],[(.039,.047),(.046,.049),(.049,.049),(.047,.045),(.043,.041),(.040,.037)],'#f5d3c4',['Chest','Shoulder.'+suf,'UpperArm.'+suf],16,'body',True)
  # Narrow black vest straps, flat woven geometric trim rather than arbitrary circles.
  a0=np.array([[s*.096,1.386,.038],[s*.115,1.352,.048],[s*.110,1.300,.077],[s*.109,1.249,.098],[s*.107,1.193,.080]])
  a1=a0+np.array([s*.015,-.001,.003]);surf=np.stack([a0,(a0+a1)/2+np.array([0,0,.002]),a1],1)
  shell_panel('Chest harness strap '+suf,surf,None,'#313845','Chest',.002,'garment')
  for yy,zz in [(1.345,.054),(1.320,.068),(1.290,.082)]:ellipsoid('Harness buckle '+suf+str(yy),[s*.114,yy,zz],[.012,.009,.004],'#4c5665','Chest',8,4,'detail')
  # White sleeve body in A pose; angular elbow bends and actual wide cuff.
  route=[[s*.189,1.277,.004],[s*.207,1.219,.006],[s*.229,1.145,.008],[s*.246,1.103,.009],[s*.272,1.04,.012],[s*.302,.970,.012],[s*.326,.912,.012]]
  tube('White tailored detached sleeve '+suf,route,[(.062,.062),(.064,.056),(.058,.049),(.057,.049),(.051,.046),(.048,.043),(.043,.042)],'#e5e8f1',['UpperArm.'+suf,'Forearm.'+suf,'Hand.'+suf],18,'garment')
  tube('Wide cuff '+suf,[[s*.31,.945,.012],[s*.327,.905,.012]],[(.052,.049),(.054,.050)],'#f4f4fa',['Forearm.'+suf,'Hand.'+suf],18,'garment')
  buttons('Cuff clasp '+suf,[s*.349,.924,.052],'#b3bacb','Forearm.'+suf,.009)
  glove(s,suf)
 # Black upper-arm armband on right side of the front design (character left convention recorded in authoring protocol).
 s=1;suf='R'
 tube('Asymmetric dark upper arm band',[[s*.200,1.244,.005],[s*.220,1.184,.006]],[(.064,.061),(.061,.053)],'#283242',['UpperArm.R','Forearm.R'],18,'garment')
 # Cross detail straps on surface, deliberately simple geometric reference signature.
 for k,(y,x) in enumerate([(1.156,.247),(1.118,.258)]):
  for dx in [-1,1]:tube('Sleeve cross mark '+str(k)+str(dx),[[x-.016,y+.014*dx,.057],[x+.020,y-.014*dx,.059]],[.0026,.0026],'#465267',['UpperArm.R','Forearm.R'],6,'detail')
 # Curved multi-station coat shell across back; open central front, not a two-border interpolation.
 coat_sections=[(1.303,.159,.062,.075,.84),(1.248,.165,.075,.086,.84),(1.178,.170,.078,.096,.83),(1.102,.166,.079,.092,.81),(1.007,.158,.080,.094,.83),
 (.905,.195,.081,.116,.86),(.780,.219,.096,.130,.88),(.650,.245,.105,.138,.89),(.500,.278,.110,.147,.94),(.390,.296,.111,.153,.96),(.278,.303,.116,.158,.96)]
 S=[];C0=[];nt=42
 for i,(y,a,bf,bb,lo)in enumerate(coat_sections):
  angle=np.linspace(lo,2*np.pi-lo,nt);co=np.cos(angle);ss=np.sin(angle);u=i/(len(coat_sections)-1)
  # Fold envelope: cloth interior guide stations, not arbitrary noisy normal displacement.
  wave=(.003+.013*u)*np.cos(4*angle+.9*u)*(np.sin(np.pi*u)**.6)
  x=(a+wave)*ss
  z=-.008+np.where(co>0,bf,bb)*co+wave*.65*co
  yf=y+(.020*(1-abs(ss))-.035*abs(ss))*u**3
  S.append(np.c_[x,np.full(nt,yf),z])
  fold=np.clip(.48+.52*np.cos(4*angle+.9*u),0,1)**3*.20*u
  C0.extend(mix(srgb('#eef0f5'),srgb('#c0c7dc'),fold[:,None]))
 S=np.array(S);shell_panel('Long open white coat · curved multi-station wrap',S,None,np.array(C0),['Chest','Spine','Hips'],.0028,'garment')
 # Real waist sash visible on the coat rear, fitted to its existing surface not a generic ring.
 wa=[]
 for fr in [.82,1.19]:
  d=fr-1
  forrow=(S[4]+d*(S[3]-S[4]) if d>=0 else S[4]-d*(S[5]-S[4]))
  p=forrow.copy();ang=np.linspace(coat_sections[4][4],2*np.pi-coat_sections[4][4],nt)
  p[:,0]+=.003*np.sin(ang);p[:,2]+=.004*np.cos(ang);wa.append(p)
 shell_panel('Rear coat waist adjustment band',np.array(wa),None,'#cdd3df','Hips',.002,'garment')
 # Separate visible front trim integrated to base coat boundary; narrow binding in same geometry.
 for j,suf in [(0,'R'),(-1,'L')]:
  rail=S[:,j].copy();rail[:,2]+=.0025
  # Thin edge tape along known physical front rail.
  tube('Front coat binding '+suf,rail,[.0042]*len(rail),'#f8fafc',['Chest','Spine','Hips'],7,'garment')
 # Flapped off-shoulder lapels: broad curved sheet follows shoulder-to-arm rim.
 for s,suf in [(-1,'L'),(1,'R')]:
  coords=[]
  for c in [[.114,1.343,.076,.183,1.330,.057,.201,1.346,.012],[.126,1.307,.089,.197,1.304,.075,.265,1.289,.033],[.140,1.263,.092,.189,1.255,.074,.229,1.261,.038],[.146,1.221,.083,.174,1.207,.074,.187,1.201,.042]]:
   # three independently authored interior anchors per section.
   p=np.array(c).reshape(3,3);p[:,0]*=s;coords.append(p)
  coords=np.array(coords)
  # interpolate 7 crosspoints along each arc with curved loft
  surf=np.array([np.stack([PchipInterpolator([0,.5,1],q[:,k])(np.linspace(0,1,7))for k in range(3)],1)for q in coords])
  shell_panel('Rolled outer lapel '+suf,surf,None,'#f5f5f9',['Chest','UpperArm.'+suf],.0035,'garment')
 # Pants and boots.
 pants()
 rows_mesh('Broad waist utility belt',[(.975,0,0,.137,.072,.073),(1.019,0,0,.125,.063,.065)],32,'#2c303b','Hips',part='garment')
 # rectangular rounded belt buckle actual dark hardware
 def box(name,c,size,color,bone,part='detail'):
  p=np.array([[a,b,d]for d in [-1,1]for b in [-1,1]for a in [-1,1]],float)*np.array(size)/2+c
  f=np.array([[0,2,3],[0,3,1],[4,5,7],[4,7,6],[0,1,5],[0,5,4],[2,6,7],[2,7,3],[0,4,6],[0,6,2],[1,3,7],[1,7,5]])
  return add(name,p,f,color,bone,closed=True,part=part)
 box('Utility front belt buckle',[.032,.998,.074],[.036,.043,.008],'#9fa8b8','Hips')
 box('Buckle dark inset',[.032,.998,.080],[.024,.030,.004],'#393e4b','Hips')
 for x in [-.074,-.032,.086,.112]:box('Belt loops '+str(x),[x,.998,.066],[.014,.043,.009],'#59606f','Hips')
 # native costume hip strap on one thigh and nonfunctional closed equipment pouch (no weapon).
 tube('Diagonal asymmetric utility strap',[[.015,.971,.074],[.057,.940,.080],[.092,.898,.071],[.118,.857,.050]],[.0085]*4,'#363d49',['Hips','Thigh.R'],8,'detail')
 rows_mesh('Right thigh equipment band',[(.749,.071,.005,.059,.060,.057),(.779,.071,.005,.060,.059,.057)],20,'#323946','Thigh.R',part='detail')
 box('Hip equipment pouch',[.137,.835,.012],[.030,.154,.054],'#262d3c','Thigh.R')
 for y in [.765,.795,.831,.861,.895]:buttons('Hip strap rivet '+str(y),[.122,y,.060],'#87919e','Thigh.R',.0045)
 for s,suf in [(-1,'L'),(1,'R')]:
  # Actual knee protective plate (curved layered structure, not big oval).
  q=np.array([[s*.07-.035,.590,.053],[s*.07+.035,.590,.053],[s*.07+.042,.548,.063],[s*.07+.030,.490,.054],[s*.07-.030,.490,.054],[s*.07-.042,.548,.063]])
  c=q.mean(0);c[2]+=.013;p=np.vstack([q,c,q-np.array([0,0,.008]),c-np.array([0,0,.008])]);f=[]
  for j in range(6):k=(j+1)%6;f.extend([[6,j,k],[13,7+k,7+j],[j,7+j,7+k],[j,7+k,k]])
  add('Angular knee guard '+suf,p,np.array(f),'#353f4d','Shin.'+suf,closed=True,part='detail')
  for dx in [-.031,.031]:ellipsoid('Knee pad side fastener '+suf+str(dx),[s*.07+dx,.535,.061],[.006,.017,.005],'#667486','Shin.'+suf,8,4)
  # Boot shaft, instep and rounded toe all one solid surface. Multi-angle source heel/sole proportions.
  bx=s*.069
  boot=[(.384,bx,.004,.046,.043,.046),(.354,bx,.004,.045,.041,.045),(.306,bx,.004,.042,.036,.044),(.245,bx,.001,.038,.031,.037),(.190,bx,.002,.035,.031,.032),(.136,bx,.006,.036,.040,.028),(.095,bx,.021,.040,.061,.043),(.060,bx,.028,.043,.084,.051),(.034,bx,.029,.046,.089,.056),(.018,bx,.029,.045,.089,.054)]
  rows_mesh('Tall fitted tactical boot '+suf,boot,20,'#252c37',['Shin.'+suf,'Foot.'+suf,'Toe.'+suf],part='garment')
  rows_mesh('Boot layered rubber sole '+suf,[(.009,bx,.027,.048,.091,.056),(.021,bx,.030,.047,.093,.057),(.032,bx,.030,.048,.091,.057)],20,'#171b23','Foot.'+suf,part='garment')
  rows_mesh('Tall boot cuff trim '+suf,[(.363,bx,.004,.047,.045,.046),(.388,bx,.004,.047,.045,.046)],20,'#3b4656','Shin.'+suf,part='garment')
  # Front tongue/laces and source small blue toe trim, geometry follows boot front.
  for j,y in enumerate(np.linspace(.156,.344,6)):
   zz=.042
   for d in [-1,1]:tube('Boot lace '+suf+str(j)+str(d),[[bx-.021,y-.012*d,zz],[bx+.021,y+.012*d,zz]],[.0027,.0027],'#545e6d','Shin.'+suf,6,'detail')
  tube('Boot blue toe accent '+suf,[[bx-.016,.049,.114],[bx,.050,.119],[bx+.016,.049,.114]],[.0025,.0027,.0025],'#3766ad','Foot.'+suf,7,'detail')
 timings['body_s']=time.monotonic()-t
def export(out):
 t=time.monotonic();b=bytearray();views=[];access=[]
 def ac(a,typ=None,target=None,mm=False):
  a=np.asarray(a);assert np.isfinite(a).all()
  if a.dtype==np.uint32:comp=5125
  elif a.dtype==np.uint16:comp=5123
  else:a=a.astype(np.float32);comp=5126
  if typ is None:typ='SCALAR'if a.ndim==1 else'VEC'+str(a.shape[1])
  n=len(a);start=len(b);v={'buffer':0,'byteOffset':start,'byteLength':a.nbytes}
  if target:v['target']=target
  views.append(v);b.extend(a.tobytes());b.extend(b'\0'*((-len(b))%4))
  x={'bufferView':len(views)-1,'componentType':comp,'count':n,'type':typ}
  if mm:x['min']=np.asarray(a.min(0)).reshape(-1).tolist();x['max']=np.asarray(a.max(0)).reshape(-1).tolist()
  access.append(x);return len(access)-1
 mats=[]
 for unlit,double in [(False,False),(True,False),(False,True),(True,True)]:
  mat={'name':('Flat authored pigment'if unlit else 'Rough costume surface')+(' · two sided'if double else ''),'pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],'metallicFactor':0,'roughnessFactor':.9},'doubleSided':double}
  if unlit:mat['extensions']={'KHR_materials_unlit':{}}
  mats.append(mat)
 nodes=[];meshes=[];jids=list(range(len(bones)));roots=[0]
 for i,q in enumerate(bones):
  node={'name':q['name'],'translation':(q['p']-(bones[q['parent']]['p']if q['parent'] is not None else np.zeros(3))).tolist()}
  ch=[j for j,p in enumerate(bones)if p['parent']==i]
  if ch:node['children']=ch
  nodes.append(node)
 IB=[]
 for g in bones:
  m=np.eye(4);m[:3,3]=-g['p'];IB.append(m.T.reshape(-1))
 ib=ac(IB,'MAT4');skin={'joints':jids,'inverseBindMatrices':ib,'skeleton':0,'name':'Pilot native body and groom rig'}
 records=[]
 for q in M:
  attrs={'POSITION':ac(q['P'],target=34962,mm=True),'NORMAL':ac(q['N'],target=34962),'TEXCOORD_0':ac(q['UV'],target=34962),'COLOR_0':ac(q['C'],target=34962),'JOINTS_0':ac(q['J'],target=34962),'WEIGHTS_0':ac(q['W'],target=34962)}
  primitive={'attributes':attrs,'indices':ac(q['F'].ravel(),target=34963),'material':int(q['unlit'])+2*int(q['double']),'mode':4}
  mesh={'name':q['name'],'primitives':[primitive],'extras':{'semantic_part':q['part'],'expected_closed':q['closed']}}
  if q['morph']:
   primitive['targets']=[{'POSITION':ac(a,target=34962)}for a in q['morph'].values()];mesh['weights']=[0.]*len(q['morph']);mesh['extras']['targetNames']=list(q['morph'])
  nodes.append({'name':q['name'],'mesh':len(meshes),'skin':0});roots.append(len(nodes)-1);meshes.append(mesh)
  records.append({'name':q['name'],'part':q['part'],'V':len(q['P']),'T':len(q['F']),'sha256':{k:hashlib.sha256(q[k].tobytes()).hexdigest()for k in ['P','F','N','UV','J','W']}})
 animations=[]
 def animate(name,period,tracks):
  time0=np.linspace(0,period,5,dtype=np.float32);idx=ac(time0,mm=True);samp=[];chan=[]
  for bone, axis,ang in tracks:
   axis=np.asarray(axis,float);axis/=np.linalg.norm(axis);ang=np.asarray(ang,float);qq=np.c_[np.sin(ang[:,None]/2)*axis[None,:],np.cos(ang/2)]
   samp.append({'input':idx,'output':ac(qq),'interpolation':'LINEAR'});chan.append({'sampler':len(samp)-1,'target':{'node':names[bone],'path':'rotation'}})
  animations.append({'name':name,'samplers':samp,'channels':chan})
 animate('Idle_Look',4,[('Head',[0,1,0],[0,.09,0,-.09,0]),('Chest',[1,0,0],[0,.016,0,-.013,0]),('Hair.L',[0,0,1],[0,.018,0,-.013,0]),('Hair.R',[0,0,1],[0,-.013,0,.020,0])])
 a=[]
 for sign,suf in [(-1,'L'),(1,'R')]:
  a.extend([('Thigh.'+suf,[1,0,0],[0,sign*.26,0,-sign*.26,0]),('Shin.'+suf,[1,0,0],[.04,.27 if sign>0 else .06,.04,.06 if sign>0 else .27,.04]),('UpperArm.'+suf,[1,0,0],[0,-sign*.19,0,sign*.19,0]),('Forearm.'+suf,[1,0,0],[.025,.06,.025,.035,.025]),('Coat.'+suf,[1,0,0],[0,sign*.06,0,-sign*.06,0])])
 animate('Walk_Loop',1.2,a)
 obj={'asset':{'version':'2.0','generator':'Animake independent Pilot role rebuild 62 · native authoring'},'scene':0,'scenes':[{'nodes':roots}],'nodes':nodes,'meshes':meshes,'materials':mats,'skins':[skin],'animations':animations,'extensionsUsed':['KHR_materials_unlit'],'buffers':[{'byteLength':len(b)}],'bufferViews':views,'accessors':access}
 j=json.dumps(obj,separators=(',',':'),allow_nan=False,ensure_ascii=True).encode();j+=b' '*((-len(j))%4);result=b'glTF'+struct.pack('<II',2,12+8+len(j)+8+len(b))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(b),b'BIN\0')+b
 out.write_bytes(result);timings['export_s']=time.monotonic()-t
 rec={'glb':out.name,'sha256':hashlib.sha256(result).hexdigest(),'bytes':len(result),'V':sum(x['V']for x in records),'T':sum(x['T']for x in records),'meshes':records,'bones':list(names),'animations':[x['name']for x in animations],'timings_s':timings,'source_kind':'independently authored role; measured/generated concept views; no previous role geometry used'}
 (D/'build-receipt.json').write_text(json.dumps(rec,indent=2));print('EXPORTED',rec['V'],rec['T'],len(records),len(bones),len(result),rec['sha256'],timings,flush=True)
if __name__=='__main__':
 face();print('head',len(M),sum(len(x['F'])for x in M),flush=True);hair();print('hair',len(M),sum(len(x['F'])for x in M),flush=True);body();print('body',len(M),sum(len(x['F'])for x in M),flush=True);export(D/'candidate.glb')
