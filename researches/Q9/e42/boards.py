"""Actual frozen stock color/owner/smooth-normal compare, plus held physical stats."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent;J=lambda p:json.load(open(D/p));r=J('result.json');g=J('geometry-result.json');cfg=J('config.json')
font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
names=['Open mantle panel l/0','Open mantle panel r/0']
def load(a,k):return np.load(D/'held-render'/f'{a}-{k}.npz')
def mask(x):
 z=x['owner'];return ((z[...,0]==249)&(z[...,1]==0)&(z[...,2]==0))|((z[...,0]==30)&(z[...,1]==1)&(z[...,2]==0))
def board(ids,file,S=260,close=True):
 H=S+50;head=66;cols=4 if close else 2;im=Image.new('RGB',(cols*S+16,head+len(ids)*H),(248,247,243));d=ImageDraw.Draw(im)
 d.text((8,5),'Native paired mantle: original exterior owner weights',fill='#15202d',font=font(24))
 d.text((8,36),f'Actual native source/B | original P/I unchanged, inner J/W only | strict {r["passed"]}/{r["total"]}',fill='#3d5265',font=font(15))
 for i,k in enumerate(ids):
    a,b=load('A',k),load('B',k);case=next(q for q in cfg['heldStates']if q['id']==k);y=head+i*H
    M=mask(a)|mask(b);vv=np.argwhere(M);lo=np.maximum(vv.min(0)-12,0)if close and len(vv)else np.array([0,0]);hi=np.minimum(vv.max(0)+13,480)if close and len(vv)else np.array([480,480])
    d.text((8,y),f'{k}: {case["clip"] or "Default native rest"}, t={case["time"]:.2f}s',font=font(15),fill='#182633')
    imgs=[(a['color'],'A original stock'),(b['color'],'B paired weights')]
    if close:imgs.extend([(a['normal'],'A actual smooth normal'),(b['normal'],'B actual smooth normal')])
    for j,(x,txt)in enumerate(imgs):
        v=Image.fromarray(x[lo[0]:hi[0],lo[1]:hi[1],:3]);v.thumbnail((S,S),Image.Resampling.LANCZOS);m=Image.new('RGB',(S,S),(247,244,238));m.paste(v,((S-v.width)//2,(S-v.height)//2));im.paste(m,(8+j*S,y+22));d.text((8+j*S,y+S+25),txt,font=font(13),fill='#253746')
 im.save(D/file,quality=94)
board([x['id']for x in cfg['heldStates']],'actual-paired-owner-all.jpg',270,False)
board(['rest','return1','walk'],'actual-paired-owner-compact.jpg',270,True)
fig,ax=plt.subplots(2,2,figsize=(12.5,6.8),layout='constrained');X=np.arange(len(g['actualRows']));labs=[z['case']['id']for z in g['actualRows']]
for i,name in enumerate(names):
    for arm,color in [('A','#d77d36'),('B','#22858b')]:
        rr=[z['shells'][name][arm]for z in g['actualRows']]
        ax[i,0].plot(X,[z['actualAbsoluteNominalGapErrorMm']['P95']for z in rr],'-o',label=arm,color=color)
        ax[i,1].plot(X,[z['actualPairedNativeGapMagnitudeMm']['min']for z in rr],'-o',label=arm,color=color)
    ax[i,0].axhline(.25,color='k',ls=':',alpha=.5);ax[i,1].axhline(.9,color='k',ls=':',alpha=.5)
    ax[i,0].set(title=f'{name[:-2]} actual nominal gap error P95',ylabel='mm');ax[i,1].set(title=f'{name[:-2]} actual minimum paired gap',ylabel='mm')
    for x in ax[i]:x.set_xticks(X,labs,rotation=25,ha='right');x.legend();x.grid(alpha=.2)
fig.savefig(D/'actual-paired-owner-gap.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
for i,n in enumerate(names):
  s=g['allStateShellContactSummary'][n];k=['self','fixedContext'];q=[s[x]['actualOriginalRawTrianglePairCount']for x in k];w=[s[x]['actualBRawTrianglePairCount']for x in k];new=[s[x]['actualNovelExactOriginalFacePairOccurrences']for x in k]
  xx=np.arange(2);ax[i].bar(xx-.25,q,.25,label='original A',color='#979da5');ax[i].bar(xx,w,.25,label='B',color='#488d94');ax[i].bar(xx+.25,new,.25,label='B newly crossing exact IDs',color='#c65e46')
  for j,v in enumerate(new):ax[i].text(xx[j]+.25,max(v,1)*1.05,str(v),fontsize=10,ha='center')
  ax[i].set(yscale='symlog',title=n[:-2],ylabel='actual strict original triangle-pair occurrences',xticks=xx,xticklabels=k);ax[i].legend();ax[i].grid(axis='y',alpha=.2)
fig.savefig(D/'actual-paired-owner-contacts.png',dpi=170);plt.close(fig)
