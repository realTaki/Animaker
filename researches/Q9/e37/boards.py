"""Actual ordinary color and native geometry projections, no candidate changes or re-scoring."""
from source import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from PIL import Image,ImageDraw,ImageFont
E=D/'held-render';res=json.load(open(D/'result.json'));geom=json.load(open(D/'geometry-result.json'));cand=json.load(open(D/'candidate-receipt.json'));q=json.load(open(D/'config.json'))
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',14);small=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',12);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',23)
imageRows={r['actualCase']['id']:r for r in res['actualImageCases']}
def colorboard(ids,name,sz=315):
    im=Image.new('RGB',(sz*3,81+len(ids)*(sz+29)),'white');d=ImageDraw.Draw(im);d.text((8,8),'Actual native paired boot-shell reduction',font=bold,fill='#263951')
    d.text((8,38),f'Native source 10,192T / A exterior / B paired wall (both 2,600T per boot), {res["passed"]}/{res["total"]} gates.',font=font,fill='#334155')
    d.text((8,57),'Same native stance/gait, all other source geometry, rig and material unchanged.',font=font,fill='#334155')
    for row,id in enumerate(ids):
        for col,a in enumerate(['Source','A','B']):
            x=col*sz;y=81+row*(sz+29);v=np.load(E/f'{a}-{id}.npz')['color'];img=Image.fromarray(v).convert('RGB').resize((sz,sz),Image.Resampling.LANCZOS);im.paste(img,(x,y));lab=f'{id} | {a}'
            if a!='Source':lab+=f' | boot IoU {imageRows[id]["arms"][a]["actualIoU"]:.4f}'
            d.text((x+3,y+sz+5),lab,font=small,fill='#253950')
    im.save(D/name,quality=94)
colorboard(['rest','stride-a','walk-b'],'actual-boot-lod-compact.jpg')
colorboard([x['id']for x in q['cases']],'actual-boot-lod-all.jpg',sz=260)
# Actual native wire geometry at rest and new gait; all sourced ordinary native mesh vertices.
model={'Source':PosedGLB(SRC),'A':PosedGLB(D/'candidates/A.glb'),'B':PosedGLB(D/'candidates/B.glb')}
fig,ax=plt.subplots(2,3,figsize=(10,8.5),layout='constrained');fig.suptitle('Actual native boot upper wire (left side, original geometry and retained paired grid)')
for i,case in enumerate([q['cases'][0],q['cases'][-1]]):
 pose={'clip':case['clip'],'time':case['time']}if case['clip']else {}
 for j,(a,g)in enumerate(model.items()):
  p=g.parts(only=['Suede boot l'],**pose)[0];P=p.points[:,[2,1]]*1000;F=p.triangles;n=4992 if a=='Source'else 1248
  e=np.sort(np.concatenate([F[:n][:,[0,1]],F[:n][:,[1,2]],F[:n][:,[2,0]]]),axis=1);e=np.unique(e,axis=0)
  ax[i,j].add_collection(LineCollection(P[e],colors='#4c6f86',linewidths=.25 if a=='Source'else .55));ax[i,j].autoscale();ax[i,j].set_aspect('equal');ax[i,j].set_title(f'{case["id"]} | {a} | {len(F):,} T')
  ax[i,j].set_xlabel('native Z mm');ax[i,j].set_ylabel('native Y mm')
fig.savefig(D/'actual-boot-lod-wire.jpg',dpi=150);plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(12,4.5),layout='constrained');fig.suptitle('Actual held paired shell LOD: source correspondence and native strict contact')
agg=res['actualHeldPooledP95MM']
for i,s in enumerate(['l','r','pooled']):
 for j,a in enumerate(['A','B']):
  x=i*3+j;co=['#5c7d9a','#5ba697'][j];ax[0].bar(x,agg[a][s]['surface'],color=co);ax[1].bar(x,agg[a][s]['gap'],color=co)
for k,t in enumerate(['Held surface P95 mm','Held gap-vector error P95 mm']):
 ax[k].set_xticks([0,1,3,4,6,7],['L A','L B','R A','R B','All A','All B'],rotation=25);ax[k].set_title(t);ax[k].grid(axis='y',alpha=.25)
for i,s in enumerate(['l','r']):
 for j,a in enumerate(['A','B']):
  ax[2].bar(i*3+j,sum(x['sides'][s]['arms'][a]['actualNewOriginalContextFaceIDs']for x in geom['actualCases']),color=['#5c7d9a','#5ba697'][j])
ax[2].set_xticks([0,1,3,4],['L A','L B','R A','R B']);ax[2].set_title('New stable context-face IDs\nsummed actual states');ax[2].grid(axis='y',alpha=.25)
fig.savefig(D/'actual-boot-lod-metrics.png',dpi=150);plt.close(fig)
print({k:S(D/k)for k in ['actual-boot-lod-compact.jpg','actual-boot-lod-all.jpg','actual-boot-lod-wire.jpg','actual-boot-lod-metrics.png']})
