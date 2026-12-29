"""Actual observed front normal raster and side support + independent donor seed qualification."""
import os
from pathlib import Path
import sys,json,hashlib,time,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']);sys.path[:0]=[os.environ['ANIMAKE_DONOR_HELPERS'],str(R/'base/qa')]
from donor_probe import raw_zip,patch_assets,mesh_data,components
from render_views import Camera,raster,clay
from strict_crossing_gate import exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rawsha(x):return hashlib.sha256(x).hexdigest()
def load(name):
 raw=patch_assets()[0]['PC_akane.fbx'] if name=='Akane'else raw_zip('Sick_v1.1.zip','Sick.fbx')
 g=mesh_data(raw)['Body'];cc=components(g['P'],g['F'])[0];u=np.sort(cc['rawVIndices']);ids=np.repeat(np.arange(len(g['F'])),[len(x)-2 for x in g['F']]);P=g['P'][u];I=np.searchsorted(u,g['T'][np.isin(ids,cc['rawFaceIndices'])]);return raw,g,u,P,I
def shape_observed(P,T):
 center=(P.min(0)+P.max(0))/2;span=np.ptp(P,axis=0).max()*1.2;c0=Camera(center,span,0,0,(512,512));c1=Camera(center,span,90,0,(512,512));h,_,_=raster(c0(P),T,c0.size,one_sided=False);q=h>=0;yy,xx=np.nonzero(q);xlo=center[0]+(xx.min()-256)*span/512;xhi=center[0]+(xx.max()+1-256)*span/512;yt=center[1]-(yy.min()-256)*span/512;yb=center[1]-(yy.max()+1-256)*span/512
 h,_,_=raster(c1(P),T,c1.size,one_sided=False);B=h>=0;lo=int(yy.min()+.60*(yy.max()-yy.min()));hi=int(yy.min()+.82*(yy.max()-yy.min()));rows=[y for y in range(lo,hi+1)if B[y].any()];left=np.array([np.flatnonzero(B[y])[0]for y in rows]);r0=np.array(rows)[left==left.min()];n=float(np.median(r0));ny=center[1]-(n+.5-256)*span/512;nz=center[2]-(float(left.min())-256)*span/512
 return dict(centerx=float((xlo+xhi)/2),width=float(xhi-xlo),top=float(yt),bottom=float(yb),height=float(yt-yb),noseY=float(ny),noseZ=float(nz),noseRasterY=n,sourceCameraInfo=[c0.describe(),c1.describe()]),q,B
def norm(P,T):
 n=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);a=np.linalg.norm(n,axis=1);return n/np.maximum(a[:,None],1e-30),a
def support(P,T,y,act):
 # Actual known donor support at horizontal slice: max z over triangle-edge intersection endpoints.
 all0=[]
 for j,k in ((0,1),(1,2),(2,0)):
  M=P[T[:,j]];N=P[T[:,k]];ok=((M[:,1]-y)*(N[:,1]-y)<=0)&(np.abs(N[:,1]-M[:,1])>1e-12)
  ids=np.flatnonzero(ok);t=(y-M[ids,1])/(N[ids,1]-M[ids,1]);q=M[ids]+t[:,None]*(N[ids]-M[ids])
  if len(ids):
   jj=int(np.argmax(q[:,2]));i=int(ids[jj]);v=np.zeros(3);v[j]=1-t[jj];v[k]=t[jj];all0.append((float(q[jj,2]),i,v))
 if not all0:return None
 z,i,v=max(all0,key=lambda a:(a[0],-a[1]));return {'donorInitialZ':z,'donorTriangle':i,'bary':v.tolist(),'activeWeight':float(v@act[T[i]])}
if __name__=='__main__':
 st=time.monotonic();rb,gb,ub,P,T=load('Sick');rt,gt,ut,Q,J=load('Akane')
 assert rawsha(rb)=='320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074' and rawsha(rt)=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
 assert (len(P),len(T),len(Q),len(J))==(1695,3306,1079,2128)
 a,af,ap=shape_observed(P,T);b,bf,bp=shape_observed(Q,J)
 sx=b['width']/a['width'];sy=(b['noseY']-b['bottom'])/(a['noseY']-a['bottom']);A=np.array([sx,sy,sx]);off=np.array([b['centerx']-sx*a['centerx'],b['noseY']-sy*a['noseY'],b['noseZ']-sx*a['noseZ']]);U=P*A+off
 roi=[b['centerx']-.22*b['width'],b['centerx']+.22*b['width'],b['noseY']-.075*b['height'],b['noseY']+.10*b['height']]
 c0=Camera([b['centerx'],(b['top']+b['bottom'])/2,b['noseZ']-.5*b['width']],1.2*b['height'],0,0,(512,512));c1=Camera(c0.target,c0.span,90,0,(512,512))
 h,bar,depth=raster(c0(U),T,c0.size,one_sided=False);hit=np.unique(h[h>=0]);vis=np.unique(T[hit]);x,y=U[:,0],U[:,1];active=(x>roi[0])&(x<roi[1])&(y>roi[2])&(y<roi[3])&np.isin(np.arange(len(U)),vis);incident=np.any(active[T],axis=1)
 xy=(U[:,:2]-np.array([roi[0],roi[2]]))/np.array([roi[1]-roi[0],roi[3]-roi[2]]);taper=np.zeros(len(U));taper[active]=np.sin(np.pi*xy[active,0])**2*np.sin(np.pi*xy[active,1])**2
 H,B,Dep=raster(c0(Q),J,c0.size,one_sided=False);target=H>=0;N,area=norm(Q,J)
 pixels=np.zeros((512,512,3));pixels[target]=N[H[target]]
 gx=c0.target[0]+(np.arange(512)+.5-256)*c0.span/512;gy=c0.target[1]-(np.arange(512)+.5-256)*c0.span/512;X,Y=np.meshgrid(gx,gy);roiPixels=(X>roi[0])&(X<roi[1])&(Y>roi[2])&(Y<roi[3])
 sourceLocal=target&roiPixels&(pixels[:,:,2]>.25);targetLocalT=np.unique(H[sourceLocal]);node,area0=norm(U,T);sourcePairs=exact(Q.astype(float),J,np.ones(len(J),bool));basePairs=exact(U.astype(float),T,np.ones(len(T),bool))
 initialTouch=int(np.sum(incident[basePairs].any(1)));targetTouch=int(np.sum(np.isin(sourcePairs,targetLocalT).any(1)));assert initialTouch==targetTouch==0 and not np.any(area0[incident]<1e-12)and not np.any(area[targetLocalT]<1e-12)
 Z=U[T][:,:,:2];xyarea=np.abs(np.cross(np.c_[Z[:,1]-Z[:,0],np.zeros(len(T))],np.c_[Z[:,2]-Z[:,0],np.zeros(len(T))])[:,2]);valid=sourceLocal&(h>=0)&incident[np.maximum(h,0)]&(xyarea[np.maximum(h,0)]>1e-12)
 # Target side frontmost pixel support at same measured y rows; known donor edge maximum interpolation.
 H1,_,_=raster(c1(Q),J,c1.size,one_sided=False);profile=H1>=0;supports=[]
 for f in [.15,.325,.5,.675,.85]:
  y0=roi[2]+f*(roi[3]-roi[2]);r=int(np.argmin(abs(gy-y0)));row=profile[r];pix=np.flatnonzero(row);seen=support(U,T,float(gy[r]),active)
  d={'fractionOfROI':f,'pixelRow':r,'measuredY':float(gy[r]),'sourceObservedForwardZ':None if not len(pix)else float(c1.target[2]-(pix[0]-256)*c1.span/512),'donorSupport':seen}
  d['eligible']=bool(len(pix)and seen is not None and seen['activeWeight']>=.1);supports.append(d)
 qualified=bool(active.sum()>=100 and valid.sum()>=5000 and sum(z['eligible']for z in supports)>=3)
 O=D/'observations';O.mkdir(exist_ok=True);K=D/'private-donor';K.mkdir(exist_ok=True,mode=0o700);E=D/'private-target';E.mkdir(exist_ok=True,mode=0o700)
 np.savez(K/'registered-donor.npz',P=U,I=T,active=active,taper=taper,nativeIndices=ub)
 np.savez(E/'target-native-skin.npz',P=Q,I=J)
 # Observed target raster contains only geometric normal and valid/visible support, no target XYZ/depth.
 np.savez(O/'geometric-normal-observation.npz',normalWorld=pixels.astype('f4'),visible=target,valid=sourceLocal)
 for name,img in [('target-front-mask.png',target.astype('uint8')*255),('target-profile-mask.png',profile.astype('uint8')*255),('target-front-clay.png',clay(Q,J,H,c0)),('target-profile-clay.png',clay(Q,J,H1,c1)),('donor-initial-front-clay.png',clay(U,T,h,c0))]:
  Image.fromarray(img).save(O/name)
 nmap=np.full((512,512,3),248,np.uint8);nmap[target]=np.rint((pixels[target]+1)*127.5).astype('uint8');Image.fromarray(nmap).save(O/'target-front-geometric-normal.png')
 # Qualified source/target source physical defects recorded separately.
 rec={'sourceOriginalDonorSHA':rawsha(rb),'sourceOriginalTargetSHA':rawsha(rt),'donorObservationGauge':a,'targetObservationGauge':b,'registeredDonorAffineScale':A.tolist(),'registeredDonorAffineShift':off.tolist(),'commonCamera':c0.describe(),'profileCamera':c1.describe(),'roiXYM':roi,'activeDonorV':int(active.sum()),'activeIncidentTriangles':int(incident.sum()),'actualValidSharedNormalPixels':int(valid.sum()),'actualSupportedDonorFacets':int(len(np.unique(h[valid]))),'profileSupportObservations':supports,'validProfileSupportCount':sum(z['eligible']for z in supports),'globalDonorSourcePairs':len(basePairs),'globalDonorSourceDegenerate':int((area0<1e-12).sum()),'localDonorStrictTouch':initialTouch,'localDonorDegenerate':int((area0[incident]<1e-12).sum()),'globalTargetSourcePairs':len(sourcePairs),'globalTargetSourceDegenerate':int((area<1e-12).sum()),'targetLocalVisibleFacets':len(targetLocalT),'targetLocalStrictTouch':targetTouch,'targetLocalDegenerate':int((area[targetLocalT]<1e-12).sum()),'qualified':qualified,'donorInputSHA':sha(K/'registered-donor.npz'),'privateTargetTruthSHA':sha(E/'target-native-skin.npz'),'observedRasterSha':{p.name:sha(p)for p in sorted(O.glob('*'))},'elapsedAcquisitionSeconds':time.monotonic()-st}
 (D/'qualification-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
 # Source-safe observer receipt deliberately excludes target true geometry path/content; only actual q, observed profile and hashes.
 obs={k:rec[k]for k in ['registeredDonorAffineScale','registeredDonorAffineShift','commonCamera','profileCamera','roiXYM','activeDonorV','activeIncidentTriangles','actualValidSharedNormalPixels','actualSupportedDonorFacets','profileSupportObservations','validProfileSupportCount','qualified','donorInputSHA','observedRasterSha']};(O/'registration-and-observations.json').write_text(json.dumps(obs,indent=2)+'\n')
 font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,21);sm=ImageFont.truetype(font,14);sz=310;board=Image.new('RGB',(sz*3,sz+70),'#eeeae2');dr=ImageDraw.Draw(board);dr.text((8,4),'Actual different native source → target | shared local anterior ROI',font=F,fill='#25435a');dr.text((8,32),'Sick seed and Akane actual target. Normal raster is oracle-quality observation; no target depth to fitter.',font=sm,fill='#25435a')
 for j,(img,label)in enumerate([(Image.open(O/'donor-initial-front-clay.png'),'Sick registered donor'),(Image.open(O/'target-front-clay.png'),'Akane actual native target'),(Image.open(O/'target-front-geometric-normal.png'),'Akane measured geometric normals')]):
  im=img.convert('RGB');d=ImageDraw.Draw(im);p0,p1=c0(np.array([[roi[0],roi[2],c0.target[2]],[roi[1],roi[3],c0.target[2]]]))
  d.rectangle((p0[0],p1[1],p1[0],p0[1]),outline='#e83f44',width=2)
  if j==0:
   for x,y,z in c0(U[active]):d.ellipse((x-1,y-1,x+1,y+1),fill='#276ac5')
  board.paste(im.resize((sz,sz)),(j*sz,55));dr.text((j*sz+4,55+sz+3),label,font=sm,fill='#25435a')
 board.save(D/'actual-observation-qualification.jpg',quality=93)
 print({k:rec[k] for k in ['activeDonorV','activeIncidentTriangles','actualValidSharedNormalPixels','actualSupportedDonorFacets','validProfileSupportCount','qualified','localDonorStrictTouch','targetLocalStrictTouch']},supports,flush=True)
