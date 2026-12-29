"""Source acquisition only, anonymous actual author endpoints and private true source geometry/hidden support."""
from model import *
m=Body();assert not(D/'truth-private/target-lock.json').exists()
schedule=(('c1','Spine_M'),('c2','Chest_Slim'),('c3','Shoulder_Slim'),('c4','Chest_M'))
n={}
for y in TRAIN:
 im=m.render(m.P,y);p=D/f'observations/neutral-{y:+d}.png';n[str(y)]={'file':p.name,'rgbSHA':save_rgb(p,im)}
truth={};cases={}
for cid,k in schedule:
 P=m.points(k,1);p=D/f'truth-private/{cid}-P.npy';np.save(p,P);qual=[];views=[];vis=[];change=0
 for y in TRAIN:
  im,own,hit=m.render(P,y,extra=True);p1=D/f'observations/{cid}-{y:+d}.png'
  q=source_qual(im,own);qual.append(q);vis.extend(m.visible_body_vertex_ids(hit).tolist())
  ne=np.asarray(Image.open(D/'observations'/n[str(y)]['file']).convert('RGB'));d=xor(classes(im)[1],classes(ne)[1]);change+=d
  q['actualOrdinaryGarmentChangePixelsVsNeutral']=d;q['actualOrdinarySkinChangePixelsVsNeutral']=xor(classes(im)[0],classes(ne)[0])
  views.append({'yaw':y,'file':p1.name,'rgbSHA':save_rgb(p1,im),'sourceViewQualified':q['sourceQualified']})
 active=np.flatnonzero(np.linalg.norm(P[:m.body_n]-m.P[:m.body_n],axis=1)>1e-7);hidden=np.setdiff1d(active,np.unique(vis));hf=len(hidden)/len(active)
 truth[cid]={'actualAuthorKey':k,'authorStrength':1.,'actualTargetPSHA':sha(p),'sourceTrainPrivateViewQualification':qual,'significantBodyActiveV':len(active),'hiddenSignificantBodyActiveV':len(hidden),'trueHiddenFraction':hf,'actualRGBGarmentChangePixelsAcrossTrain':change}
 ok=all(q['sourceQualified']for q in qual)and change>=20 and len(hidden)>=30 and hf>=.1
 cases[cid]={'qualified':bool(ok),'views':views}
 print(cid,k,'eligible',ok,'actual active/hidden',len(active),len(hidden),hf,'skin change',[q['actualOrdinarySkinChangePixelsVsNeutral']for q in qual],'garment change',change,flush=True)
save_json(D/'truth-private/target-lock.json',truth);save_json(D/'observations/observation-lock.json',{'protocolSHA':sha(D/'protocol.md'),'sourceNativeFBXSHA':m.FBXSHA,'sourceAtlasSHA':m.texSHA,'actualPrivateTargetLockSHA':sha(D/'truth-private/target-lock.json'),'neutral':n,'cases':cases})
print('OBS LOCK',sha(D/'observations/observation-lock.json'),'eligible',sum(z['qualified']for z in cases.values()))
