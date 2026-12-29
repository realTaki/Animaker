"""Actual ordinary loader A/B pixel evidence and recorded palette/file-size diagnostics."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent;r=json.load(open(D/'result.json'));S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();E=D/'held-render'
rr={x['actualCase']['id']:x for v in r['actualHeldRows'].values()for x in v};font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',14);title=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',23)
def board(ids,F,label,tile=300):
    I=Image.new('RGB',(tile*2,72+len(ids)*(tile+29)),'white');d=ImageDraw.Draw(I);d.text((8,6),label,font=title,fill='#253951');d.text((8,39),f'Actual native GLTFLoader, {r["passed"]}/{r["total"]} locked technical gates, same poses/materials.',font=font,fill='#24364a')
    for k,id in enumerate(ids):
        x=rr[id]
        for j,arm in enumerate(['A','B']):
            name=x['actualSourceFrame']if arm=='A'else x['actualCandidateFrame'];a=np.load(E/f'{name}.npz')['color'];im=Image.fromarray(a).convert('RGB').resize((tile,tile),Image.Resampling.LANCZOS)
            y=72+k*(tile+29);I.paste(im,(j*tile,y));text=f'{id} | {arm} | '+('source'if arm=='A'else f'different px {x["actualComparedRGBAPixelDiff"]}')
            d.text((j*tile+4,y+tile+4),text,font=font,fill='#253951')
    I.save(D/F,quality=94)
board(['W-rest','W-blink','W-walk-b','P-rest','P-blink','P-look'],'actual-palette-compact.jpg','Actual source and compressed native skin',tile=330)
board([x['actualCase']['id']for v in r['actualHeldRows'].values()for x in v],'actual-palette-all.jpg','All actual 14 native pose pairs',tile=230)
fig,ax=plt.subplots(1,3,figsize=(11,4.4),layout='constrained');fig.suptitle('Actual native palette compaction: unchanged geometry, explicit strict validator')
for j,(role,z) in enumerate(r['roles'].items()):
  for k,a in enumerate(['A','B']):
    x=j*3+k;co=['#617d98','#6db09b'][k]
    ax[0].bar(x,z['actualSourceFileBytes'if a=='A'else 'actualCandidateFileBytes']/1e6,color=co)
    ax[1].bar(x,z['actualNativeSourceSkins'if a=='A'else 'actualCandidateLoadedSkeletons'],color=co)
    ax[2].bar(x,z['actualValidatorTargetErrorsA'if a=='A'else 'actualValidatorTargetErrorsB'],color=co)
for a,title0 in zip(ax,['Actual GLB size (decimal MB)','Actual unique loaded skeletons','Official strict skin-limit errors']):
 a.set_xticks([0,1,3,4],['Willow A','Willow B','Pilot A','Pilot B'],rotation=25);a.set_title(title0);a.grid(axis='y',alpha=.25)
fig.savefig(D/'actual-palette-metrics.png',dpi=150);plt.close(fig)
print({k:S(D/k) for k in ['actual-palette-compact.jpg','actual-palette-all.jpg','actual-palette-metrics.png']})
