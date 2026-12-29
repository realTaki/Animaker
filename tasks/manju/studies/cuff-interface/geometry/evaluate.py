from pathlib import Path
import sys,json,hashlib,time,math,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import cv2
repo,source,wd,originalStudy=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster,clay,visible_edges,faces_us
from strict_crossing_gate import exact
import renderer as rendering
T0=time.monotonic();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for l in (wd/'freeze.sha256').read_text().splitlines():a,b=l.split();assert sha(wd/b)==a
b=json.loads((wd/'build.json').read_text());A=PosedGLB(source);B=PosedGLB(wd/'candidate.glb');assert sha(source)==b['sourceSHA'] and sha(wd/'candidate.glb')==b['candidateSHA']
assert A.file.bin==B.file.bin[:len(A.file.bin)]
for k in ['nodes','skins','animations','scenes','materials','images','textures','samplers']:assert A.doc.get(k)==B.doc.get(k)
for k in ['accessors','bufferViews']:assert A.doc[k]==B.doc[k][:len(A.doc[k])]
old={n:p for _,_,n,p in A.surfaces()};new={n:p for _,_,n,p in B.surfaces()};changed={x['sleeve']for x in b['records']};select=changed|{x['cuff']for x in b['records']}
assert set(old)==set(new);assert all(old[n]==new[n]for n in old.keys()-changed)
def raw(M,n):
 _,_,_,p=next(x for x in M.surfaces()if x[2]==n);return {k:M.array(v)for k,v in p['attributes'].items()},M.triangles(n,p)
for q in b['records']:
 x,fx=raw(A,q['sleeve']);y,fy=raw(B,q['sleeve']);z,fz=raw(B,q['cuff']);assert np.array_equal(fy[:240],fx[(fx<140).all(1)])
 assert all(np.array_equal(x[k][:140],y[k][:140])and np.array_equal(y[k][140:],z[k][q['newCuffRows']])for k in x)
print('actual unchanged primitive descriptors',len(old)-len(changed),'all cuff/stripe etc exact',flush=True)
def topo(P,F):
 v,iv=np.unique(P,axis=0,return_inverse=True);f=iv.ravel()[F];tri=v[f];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);l=np.linalg.norm(n,axis=1);mx=np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2).max(1);z=l<=1e-7*np.maximum(mx,1e-30)**2;u=n/np.maximum(l,1e-30)[:,None]
 E=collections.defaultdict(list)
 for i,(a,b,c)in enumerate(f):
  for x,y in [(a,b),(b,c),(c,a)]:E[tuple(sorted((x,y)))].append((x<y,i))
 pair=[x for x in E.values()if len(x)==2];bd=[k for k,x in E.items()if len(x)==1];dc=collections.Counter(x for p in bd for x in p)
 bad=exact(v,f,np.ones(len(f),bool))
 return {'physicalV':len(v),'T':len(f),'zero':int(z.sum()),'boundary':len(bd),'over':int(sum(len(x)>2 for x in E.values())),'wrong':int(sum(x[0][0]==x[1][0]for x in pair)),'folds':int(sum(u[a[1]]@u[b[1]]<np.cos(np.radians(170))for a,b in pair if not z[a[1]] and not z[b[1]])),'boundaryDegree':dict(collections.Counter(dc.values())),'strictSelf':len(bad)},v,f
# Same selected/full context arm contact domain; actual native poses. Weld per primitive and skip unselected outside AABB.
def contacts(parts,sel):
 names=list(parts);local=[parts[n]for n in sel];vlo=np.min([p.points.min(0)for p in local],axis=0);vhi=np.max([p.points.max(0)for p in local],axis=0)
 ps=[];fs=[];owners=[];off=0
 for n,p in parts.items():
  if n not in sel and not ((p.points.max(0)>=vlo)&(p.points.min(0)<=vhi)).all():continue
  v,iv=np.unique(p.points,axis=0,return_inverse=True);f=iv.ravel()[p.triangles]
  if n not in sel:
   tri=v[f];f=f[((tri.max(1)>=vlo)&(tri.min(1)<=vhi)).all(1)]
   if not len(f):continue
  ps.append(v);fs.append(f+off);owners.extend([names.index(n)]*len(f));off+=len(v)
 P=np.vstack(ps);F=np.vstack(fs);O=np.array(owners);mask=np.isin(O,[names.index(n)for n in sel]);hits=exact(P,F,mask);cross=collections.Counter();own=collections.Counter()
 for i,j in O[hits]:
  if i==j:own[names[i]]+=1
  else:cross[tuple(sorted((names[i],names[j])))]+=1
 return {'selectedT':int(mask.sum()),'contextT':int((~mask).sum()),'self':dict(own),'strictCrossTotal':int(sum(cross.values())),'named':[{'pair':p,'count':v}for p,v in sorted(cross.items())]}
poses=[(None,0),('Gentle wave and return',.5),('Step in place and return',.5),('Look right and return',.5),('Finger flex and return',.5),('Step in place and return',.25),('Step in place and return',.75),('Step in place and return',1.)]
data=[];poseParts={}
for clip,t in poses:
 pp={k:{p.name:p for p in(m.parts(clip=clip,time=t)if clip else m.parts())}for k,m in [('prior',A),('candidate',B)]}
 assert all(np.array_equal(pp['prior'][n].points,pp['candidate'][n].points)and np.array_equal(pp['prior'][n].triangles,pp['candidate'][n].triangles)for n in old.keys()-changed)
 row={'clip':clip,'time':t,'arms':{},'sharedSeams':[]}
 for q in b['records']:
  a=pp['candidate'][q['sleeve']];z=pp['candidate'][q['cuff']]
  gap=np.linalg.norm(a.points[q['newExactSleeveSeamRows']]-z.points[q['newCuffRows']],axis=1)
  assert gap.max()<1e-8 and np.array_equal(pp['prior'][q['sleeve']].points[:140],a.points[:140])
  row['sharedSeams'].append({'side':q['side'],'maxGapM':float(gap.max())})
 for k,parts in pp.items():
  jj={}
  for q in b['records']:
   p,f,_=join([parts[q['sleeve']],parts[q['cuff']]]);jj[q['side']]=topo(p,f)[0]
  row['arms'][k]={'joinedSleeveCuff':jj,'contact':contacts(parts,select)}
  print(clip,t,k,jj,row['arms'][k]['contact']['strictCrossTotal'],flush=True)
 data.append(row);poseParts[(clip,t)]=pp
# Same historically registered body exterior cameras as C, no fit changes.
reg=json.loads((wd/'registration.json').read_text());cap=cv2.VideoCapture(str(repo/'tasks/manju/inputs/turntables/gemini-full-body-with-hair.mp4'))
shape=(540,320);height=1.6798-.01092;span=height*540/484;target=[0,(1.6798+.01092)/2,0]
before=rendering.load(source);after=rendering.load(wd/'candidate.glb');metrics=[]
full=[(0,0),(43,45),(65,90),(130,180),(195,-90),(217,-45)]
yworld=target[1]+(270-np.arange(shape[0])-.5)/(540/span)
for f,yaw in full:
 s,sm,cfg=rendering.source(cap,f,shape,484);a=rendering.render(before,yaw,target,span,shape);z=rendering.render(after,yaw,target,span,shape);roi=np.broadcast_to((yworld<1.27)[:,None],shape)
 metrics.append({'frame':f,'yawNominal':yaw,'sourceRegistration':cfg,'prior':rendering.metric(sm&roi,a['mask']&roi),'candidate':rendering.metric(sm&roi,z['mask']&roi)})
 print('SOURCE',f,metrics[-1]['prior'],metrics[-1]['candidate'],flush=True)
# Actual old gap projected band: monotone rest phase on old distal20-to-cuff18 only as diagnostic support, not exported surface.
pre=json.loads((wd/'preflight.json').read_text())
def oldband(A0,B0,side):
 q=pre['restPhase'][side];c=np.roll(np.arange(18),-q['cuffStartIndex']);a=np.r_[q['sleevePhaseRad'],q['sleevePhaseRad'][0]+2*np.pi];b=np.r_[q['cuffPhaseRad'],q['cuffPhaseRad'][0]+2*np.pi];i=j=0;f=[]
 while i<20 or j<18:
  x=i%20;y=20+j%18
  if i<20 and(j==18 or a[i+1]<=b[j+1]):f.append([x,y,(i+1)%20]);i+=1
  else:f.append([x,y,20+(j+1)%18]);j+=1
 return np.vstack([A0,B0[c]]),np.array(f)
def visible(parts,c):
 pp=list(parts.values());P,F,O=join(pp);v=c(P);tri=v[F];sel=(tri[:,:,1].max(1)>=0)&(tri[:,:,1].min(1)<c.size[0])&(tri[:,:,0].max(1)>=0)&(tri[:,:,0].min(1)<c.size[1]);F=F[sel];O=O[sel]
 h,_,z=raster(v,F,c.size,np.array([not p.two_sided for p in pp])[O]);ids=np.where(h>=0,O[np.maximum(h,0)],-1)
 sk=np.isin(ids,[i for i,p in enumerate(pp)if p.name.startswith(('skin.shared','hand.shared','leg.shared-skin'))])
 return sk,ids,z
gaps=[];shape2=(360,320);span2=.18
for clip,t in [(None,0),('Gentle wave and return',.5),('Finger flex and return',.5)]:
 pp=poseParts[(clip,t)];oldp=pp['prior']
 for side in 'LR':
  sleeve='blouse.sleeve.'+side+'/0';cuff='sleeve.cuff.'+side+'/0';S=oldp[sleeve].points[-20:];C0=oldp[cuff].points[:18];P,F=oldband(S,C0,side);ctr=C0.mean(0);a0=1 if side=='L'else -1
  for yaw in [0,45*a0,90*a0]:
   c=Camera(ctr,span2,yaw,size=shape2);hit,_,depth=raster(c(P),F,shape2,False);mask=hit>=0;record={'clip':clip,'time':t,'side':side,'yaw':yaw,'actualOldProjectedTransitionPixels':int(mask.sum())}
   for k,parts in pp.items():
    sk,ids,z=visible(parts,c);record[k]={'allVisibleSkinWithinOldBand':int((sk&mask).sum()),'oldBandForemostSkinPixels':int((sk&mask&(depth>=z-.001)).sum())}
   gaps.append(record)
print('GAP totals',[(k,sum(x[k]['oldBandForemostSkinPixels']for x in gaps))for k in ['prior','candidate']],flush=True)
# Native full context material-factor/texture CPU wrist preview, same fixed center in before and after, actual source front/profile crop.
font=lambda n:ImageFont.load_default(size=n);CW=340;CH=370
out=Image.new('RGB',(3*CW,95+4*(CH+25)),'#f7f4ee');dr=ImageDraw.Draw(out);dr.text((8,6),'Manju | actual sleeve / cuff seam continuity',font=font(24),fill='#243342');dr.text((8,37),'Exact open cuff rings, 20→18 taper, fixed hands/skin/rig. Actual native material+texture preview.',font=font(14),fill='#243342')
S0=Image.open(originalStudy/'source-train-f0.png').convert('RGB');S90=Image.open(originalStudy/'source-train-f65.png').convert('RGB')
refs=[S0.crop((417,405,504,492)),S0.crop((96,405,183,492)),S90.crop((247,405,334,492))]
for i,(yaw,s)in enumerate([(0,'L'),(0,'R'),(90,'L')]):
 dr.text((i*CW+8,66),f'{s} wrist | yaw {yaw}',font=font(15),fill='#243342')
 ctr=poseParts[(None,0)]['prior']['sleeve.cuff.'+s+'/0'].points[:18].mean(0)
 a=rendering.render(before,yaw,ctr,.18,shape2);z=rendering.render(after,yaw,ctr,.18,shape2);wi=z['clay'].copy();wi[z['wire']]=[40,71,118]
 ims=[refs[i],Image.fromarray(a['color']),Image.fromarray(z['color']),Image.fromarray(wi)]
 for j,im in enumerate(ims):
  yy=95+j*(CH+25);label=['Actual registered source (crop)','Previous C | gap','New true open cuff attachment','Actual native clay + wire'][j]
  if i==0:dr.text((8,yy),label,font=font(14),fill='#243342')
  w,h=im.size;scl=min((CW-8)/w,CH/h);im=im.resize((round(w*scl),round(h*scl)),Image.Resampling.LANCZOS)
  out.paste(im,(i*CW+(CW-im.width)//2,yy+22))
out.save(wd/'actual-cuff-board.jpg',quality=93,subsampling=0)
r={'candidateSHA':b['candidateSHA'],'sourceSHA':b['sourceSHA'],'actualUnchangedPrimitiveDescriptors':len(old)-len(changed),'exactRigMaterialMorphAnimationBINPrefix':True,'triangles':{k:sum(len(p.triangles)for p in parts.values())for k,parts in poseParts[(None,0)].items()},'poses':data,'sourceMetrics':metrics,'gapEvidence':gaps,'boardSHA':sha(wd/'actual-cuff-board.jpg'),'actualReferenceVideoSHA':sha(repo/'tasks/manju/inputs/turntables/gemini-full-body-with-hair.mp4'),'actualSourceFrontSHA':sha(originalStudy/'source-train-f0.png'),'actualSourceProfileSHA':sha(originalStudy/'source-train-f65.png'),'scope':'Actual old seam band projected into existing native wrist views, true visible skin owner and depth comparison; not a hidden skin truth or universal swept collision guarantee. Source registration historically exposed approximate. Actual native texture/albedo CPU renderer, not stock PBR.','seconds':time.monotonic()-T0}
(wd/'result.json').write_text(json.dumps(r,indent=2,default=lambda x:x.item()if isinstance(x,np.generic)else str(x))+'\n');print('FINAL',r['triangles'],r['seconds'],flush=True)
