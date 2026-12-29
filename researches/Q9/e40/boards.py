"""Presentation from already frozen actual ordinary native captures and held receipts."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent;J=lambda p:json.load(open(D/p));r=J('result.json');g=J('geometry-result.json');c=J('candidate-receipt.json');cfg=J('config.json')
font=lambda size:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',size)
names=['Open mantle panel l/0','Open mantle panel r/0']
def load(a,case):
 return np.load(D/'held-render'/f'{a}-{case}.npz')
def mantle(x):
 z=x['owner'];return ((z[...,0]==249)&(z[...,1]==0)&(z[...,2]==0))|((z[...,0]==30)&(z[...,1]==1)&(z[...,2]==0))
def rows(items,filename,S=300,close=False):
 pad=8;head=64;H=S+46;w=3*S+2*pad;h=head+len(items)*H
 im=Image.new('RGB',(w,h),(248,247,243));d=ImageDraw.Draw(im)
 d.text((8,5),'Same native Willow geometry: paired-wall diagonal choice',font=font(25),fill='#1d2936')
 d.text((8,36),f'Actual stock held poses | Original / rest-only A / pose-aware B | strict {r["passed"]}/{r["total"]}',font=font(15),fill='#45586a')
 for j,case in enumerate(items):
    y=head+j*H;X=[load(a,case)for a in ('Original','A','B')];m=np.logical_or.reduce([mantle(x)for x in X]);v=np.argwhere(m)
    if close and len(v):lo=np.maximum(v.min(0)-12,0);hi=np.minimum(v.max(0)+13,480)
    else:lo=np.array([0,0]);hi=np.array([480,480])
    info=next(x for x in cfg['heldStates']if x['id']==case)
    d.text((8,y),f'{case}, {info["clip"]}, t={info["time"]:.2f}s | same actual camera / native pose',font=font(15),fill='#17222e')
    for i,(arm,x)in enumerate(zip(('Original','Rest-only A','Pose-aware B'),X)):
        z=Image.fromarray(x['color'][lo[0]:hi[0],lo[1]:hi[1],:3]);z.thumbnail((S,S),Image.Resampling.LANCZOS)
        canvas=Image.new('RGB',(S,S),(247,244,238));canvas.paste(z,((S-z.width)//2,(S-z.height)//2))
        im.paste(canvas,(pad+i*S,y+21));d.text((pad+i*S,y+S+23),arm,font=font(14),fill='#1d2936')
 im.save(D/filename,quality=94)
rows([x['id']for x in cfg['heldStates']],'actual-native-diagonals-all.jpg',265)
rows(['standing','stride-b','walk'],'actual-native-diagonals-compact.jpg',340,True)
fig,ax=plt.subplots(2,3,figsize=(12.5,7.0),layout='constrained')
for i,n in enumerate(names):
    for k,a in enumerate(('A','B')):
       v=np.zeros(1120,dtype=int);v[c['arms'][a]['shells'][n]['selectedAlternateCellIDs']]=1
       x=ax[i,k];x.imshow(v.reshape(32,35),cmap='Blues',vmin=0,vmax=1,interpolation='nearest');x.set(title=f'{n.split("/")[0]}: {a}, {v.sum()} alternate cells',xlabel='original native across-grid cell',ylabel='original longitudinal cell')
    a=np.zeros(1120,dtype=int);b=a.copy();a[c['arms']['A']['shells'][n]['selectedAlternateCellIDs']]=1;b[c['arms']['B']['shells'][n]['selectedAlternateCellIDs']]=1
    ax[i,2].imshow((b-a).reshape(32,35),cmap='coolwarm',vmin=-1,vmax=1,interpolation='nearest');ax[i,2].set(title=f'B minus A, {np.count_nonzero(a!=b)} changed choices',xlabel='same native cell index',ylabel='same native station')
fig.suptitle('Actual authored paired-wall cell choices (not generated geometry)')
fig.savefig(D/'actual-native-diagonal-roster.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(2,2,figsize=(12,7),layout='constrained')
cases=[x['actualCase']['id']for x in g['heldRows']];X=np.arange(len(cases));colors=['#808a96','#de8a38','#32828a']
for i,n in enumerate(names):
    for z,a in enumerate(('Original','A','B')):
        vals=[];cnt=[]
        for h in g['heldRows']:
           row=h['shells'][n]
           v=row['sourceOriginal']if a=='Original'else row['arms'][a]['outline']
           vals.append(v['nativeWithinCellHingeDegreesP95Max'][0]);cnt.append(v['nativeWallCellsHingeOver30Deg'])
        ax[i,0].plot(X,vals,'-o',color=colors[z],label=a);ax[i,1].plot(X,cnt,'-o',color=colors[z],label=a)
    for x in ax[i]:x.set_xticks(X,cases,rotation=25,ha='right');x.legend();x.grid(alpha=.18)
    ax[i,0].set(title=f'{n.split("/")[0]} held hinge P95',ylabel='deg');ax[i,1].set(title=f'{n.split("/")[0]} held cells >30 deg',ylabel='count across both walls')
fig.savefig(D/'actual-native-diagonal-metrics.png',dpi=170);plt.close(fig)
