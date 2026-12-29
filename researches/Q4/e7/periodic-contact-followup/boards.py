"""Actual same-camera native stock and physical clay/wire, 168 actual held contact trajectories."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent;E=D/'evaluation';r=json.load(open(E/'physical-result.json'));s=json.load(open(D/'stock-readback-compact.json'));p=json.load(open(D/'stock-config.json'))
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
assert s['actualStockScreenshotSHA256']==sha(D/'stock.png')
f=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);small=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',13);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',23)
def header(im,title,sub):
 d=ImageDraw.Draw(im);d.text((8,8),title,font=bold,fill='#14283c');d.text((8,42),sub,font=f,fill='#394b5a');return d
T=350;im=Image.new('RGB',(4*T,2*(T+32)+78),'white');d=header(im,'Actual current Willow: exact source-axis A vs periodic leg C','Native actual Pilot walk retarget; same 215 skins, actual same camera. Floor gap improves, phase acceleration gate fails.')
stock=Image.open(D/'stock-nocull.png').convert('RGB');assert stock.size==(1400,700)
for j,arm in enumerate(['A','C']):
 for k,row in enumerate([6,88,102,161]):
  x=k*T;y=78+j*(T+32);im.paste(stock.crop((x,j*T,x+T,(j+1)*T)),(x,y))
  d.text((x+3,y+T+4),f"{arm} | held {r['held'][row]['time']:.3f}s",font=f,fill='#14283c')
  # Diagnostic floor projection line at true y=0, side camera, exact root from evaluator.
  a=np.load(E/f'{row}-{arm}-actual.npz');root=a['root'];py=y+T/2+(float(root[1])+.35)*T/.95
  if y<py<y+T:d.line((x,py,x+T,py),fill='#649b84',width=1);d.text((x+4,py-18),'floor y=0',font=small,fill='#38664d')
im.save(D/'actual-native-stock-board.jpg',quality=95)
T=285;rows=[6,88,102,161];im=Image.new('RGB',(4*T,4*(T+25)+77),'white');d=header(im,'Actual lower-limb physical meshes: native geometry clay and wire','Same real geometry and fixed frames. Green line: analytically projected floor, not an extra simulated mesh.')
for j,(arm,mode)in enumerate([('A','clay'),('C','clay'),('A','wire'),('C','wire')]):
 for k,row in enumerate(rows):
  x=k*T;y=77+j*(T+25);a=Image.open(E/f'{row}-{arm}-0-{mode}.png').convert('RGB').resize((T,T),Image.Resampling.LANCZOS);im.paste(a,(x,y));rt=np.load(E/f'{row}-{arm}-actual.npz')['root'];py=y+T/2+(float(rt[1])+.35)*T/.95
  if y<py<y+T:d.line((x,py,x+T,py),fill='#649b84',width=1)
  d.text((x+3,y+T+3),f"{arm} {mode} | {r['held'][row]['time']:.3f}s",font=f,fill='#14283c')
im.save(D/'actual-physical-clay-wire.jpg',quality=94)
# Actual trajectory from prospective measured native held arrays; mark failed derivative events.
t=np.array([k['time']for k in r['held']]);fig,ax=plt.subplots(2,3,figsize=(13,6.8),sharex=True,layout='constrained');fig.suptitle('Q4/e7 actual held — contact traces during stance; shaded core scored, red = failed velocity-jump event',fontsize=14)
for i,side in enumerate('lr'):
 z=[k['sides'][side]for k in r['held']];active=np.array([v['influence']for v in z]);core=np.array([v['core']for v in z]);
 for j,a in enumerate(ax[i]):
  a.set_xlim(0,.93);a.grid(alpha=.2)
  bottom=0 if j!=0 else -.9
  # Highlight exact core/ramp intervals by actual sample positions.
  lo,hi=a.get_ylim()
 for arm,col in [('A','#69788b'),('C','#14856d')]:
  y=np.array([v['arms'][arm]['meanAbsNormalGapMetres']for v in z])*1000;y[active<=0]=np.nan;ax[i,0].plot(t,y,label=arm,color=col)
  yy=np.array([np.sqrt(np.mean(np.asarray(v['arms'][arm]['tangentSamplesMetres'])**2))for v in z])*1000;yy[active<=0]=np.nan;ax[i,1].plot(t,yy,label=arm,color=col)
 cor=np.asarray([v['correction']for v in z]);dt=np.diff(t);v=np.diff(cor,axis=0)/dt[:,None,None];vel=np.linalg.norm(v[:,1],axis=1);ax[i,2].plot((t[1:]+t[:-1])*.5,vel,color='#b86637',label='knee correction speed')
 for event in r['loop']['events']:
  if event['side']==side and event['kneeCorrectionVelocityJumpMps']>.12:
   te=event['eventTime'];ax[i,2].axvline(te,color='#b92929',ls='--',lw=1.4)
   ax[i,2].text(te,.90,f"{event['kneeCorrectionVelocityJumpMps']:.3f}",transform=ax[i,2].get_xaxis_transform(),fontsize=8,rotation=90,va='top',ha='right',color='#992222')
 for j,a in enumerate(ax[i]):
  lo,hi=a.get_ylim();a.fill_between(t,lo,hi,where=core,color='#b6d9c4',alpha=.24,transform=a.transData,zorder=-1);a.set_ylim(lo,hi)
 ax[i,0].set_ylabel(f'{side.upper()} actual side | mm')
 ax[i,1].set_ylabel('mm');ax[i,2].set_ylabel('m/s')
for j,title in enumerate(['Other material centroid |y|','Other centroid tangent RMS','Knee correction speed (held)']):ax[0,j].set_title(title)
for a in ax[1]:a.set_xlabel('actual native cycle time (s)')
for a in ax[0]:a.legend(loc='upper right')
fig.savefig(D/'actual-contact-trajectory.png',dpi=150);plt.close(fig)
for x in [D/'actual-native-stock-board.jpg',D/'actual-physical-clay-wire.jpg',D/'actual-contact-trajectory.png']: print(x.name,sha(x))
