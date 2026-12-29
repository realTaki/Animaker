"""Acquisition-only: original authored shape/camera schedules and actual ordinary RGB training images."""
from perspective_model import *
m=Head();assert not(D/'truth-private/targets.json').exists()
schedule=(('r1','EYE_DOWN',.59,1.03),('r2','EYE_BIG',.81,1.),('r3','EYE_UP',.41,.96))
truth={};obs={}
for case,key,d,r in schedule:
 p=m.points(key,1);fn=D/f'truth-private/{case}-P.npy';np.save(fn,p)
 truth[case]={'authorKey':key,'strength':1,'distanceM':d,'ratio':r,'targetPSHA':sha(fn)}
 rows=[]
 for y in TRAIN:
  rgb=m.rgb(p,y,r,d);f=D/f'observations/{case}-{y:+d}.png';h=save_rgb(f,rgb)
  a,b=masks(rgb);yy,xx=np.nonzero(a);ok=int(b.sum())>=20 and len(xx)>3000 and min(xx.min(),yy.min())>=2 and max(xx.max(),yy.max())<=253
  rows.append({'yaw':y,'file':f.name,'rgbSHA':h,'foregroundPixels':len(xx),'redPixels':int(b.sum()),'boundsXYXY':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],'qualified':bool(ok)})
 obs[case]={'qualified':all(z['qualified']for z in rows),'views':rows}
save_json(D/'truth-private/targets.json',truth)
save_json(D/'observations/observation-lock.json',{'protocolSHA':sha(D/'protocol.md'),'privateTargetLockSHA':sha(D/'truth-private/targets.json'),'nativeSourceFBXSHA':m.rawSHA,'nativeSourceAtlasSHA':m.textureSHA,'trueCamerasAndTargetPPrivate':True,'cases':obs})
print(json.dumps(obs,indent=2));print('lock',sha(D/'observations/observation-lock.json'))
