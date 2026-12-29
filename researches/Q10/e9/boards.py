"""Post-evaluation native compositing evidence only; no scores or geometry edited."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent;E=D/'evaluation';r=json.load(open(E/'result.json'));rr={x['id']:x for x in r['results']};S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',14);small=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',12);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',22)
def board(ids,arms,name,title,sub,tile=265):
    iw=len(arms)*tile
    I=Image.new('RGB',(iw,87+len(ids)*(tile+31)),'white');d=ImageDraw.Draw(I)
    d.text((8,6),title,font=bold,fill='#263852')
    d.text((8,34),sub,font=font,fill='#253b51')
    d.text((8,55),f'Natively posed source geometry unchanged. {r["passed"]}/{r["total"]} technical gates, not art acceptance. Shadow limited to qualified skin.',font=font,fill='#253b51')
    for j,id in enumerate(ids):
        for i,arm in enumerate(arms):
            x=i*tile;y=87+j*(tile+31);im=Image.open(E/f'{id}-{arm}.png').convert('RGB').resize((tile,tile),Image.Resampling.LANCZOS);I.paste(im,(x,y))
            lab=f'{id} | {arm}'
            if arm in ['A','B']:
                z=rr[id]['arms'][arm];lab+=f' FP{z["actualFalsePositiveAcneOrBoundary"]} FN{z["actualFalseNegativeLeak"]}'
            d.text((x+3,y+tile+6),lab,font=small,fill='#293d50')
    I.save(D/name,quality=94)
board(['Willow-static-front','Willow-clip-blink','Pilot-static-oblique','Pilot-morph-blink'],['native','A','B','true'],'actual-shadow-compact.jpg','Actual native face shadow: fixed bias vs receiver plane','Native unshadowed | A constant half texel | B receiver plane | exact source-ray reference',tile=300)
board([x['id']for x in r['results']],['native','A','B','true','truth-mask'],'actual-shadow-all.jpg','All 14 actual held native shadow cases','Left to right: native, generic A, selective plane B, exact ray, qualified truth (purple hair-owned)',tile=225)
worst=[]
for role in r['roles']:
    z=[x for x in r['results']if x['role']==role];worst.append(max(z,key=lambda x:x['arms']['A']['actualFalsePositiveAcneOrBoundary'])['id']);q=max(z,key=lambda x:x['arms']['B']['actualFalseNegativeLeak']-x['arms']['A']['actualFalseNegativeLeak'])['id']
    if q not in worst:worst.append(q)
board(worst,['truth-mask','A-error','B-error'],'actual-shadow-errors.jpg','Actual source rays, selected by measured error counts','Purple = true hair cast, blue = true shadow, red = false shadow, green = leaked true shadow.',tile=360)
fig,ax=plt.subplots(1,3,figsize=(12,4.2),layout='constrained');fig.suptitle('Held actual physical shadow proxy, equal 256² map (not artist ground truth)')
for j,(role,v) in enumerate(r['roles'].items()):
    for a,arm in enumerate(['A','B']):
        z=v[arm];x=j*3+a;ax[0].bar(x,z['actualFalsePositiveAcneOrBoundary'],color=['#647d95','#5ba899'][a]);ax[1].bar(x,z['actualHairRecall']*100,color=['#647d95','#5ba899'][a]);ax[2].bar(x,z['actualBoundarySymmetricP95FinePx'],color=['#647d95','#5ba899'][a])
for a,title in zip(ax,['False shadow pixels','Actual hair-shadow recall %','Symmetric boundary p95 (fine px)']):
    a.set_xticks([0,1,3,4],['Willow A','Willow B','Pilot A','Pilot B'],rotation=20);a.set_title(title);a.grid(axis='y',alpha=.25)
ax[1].set_ylim(0,100)
fig.savefig(D/'actual-shadow-metrics.png',dpi=150);plt.close(fig)
print({k:S(D/k)for k in ['actual-shadow-compact.jpg','actual-shadow-all.jpg','actual-shadow-errors.jpg','actual-shadow-metrics.png']})
