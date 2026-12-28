"""Actual ordinary Three.js screenshot and same-camera eroded common-chart metrics."""
from common import *
from PIL import ImageDraw,ImageFont
e=json.loads((D/'evaluation.json').read_text());fr=json.loads((D/'candidate-freeze.json').read_text())
paths=['source','A','B','C'];rec={k:json.loads((D/f'{k}-consumer.png.json').read_text())for k in paths}
ims={k:np.asarray(Image.open(D/f'{k}-consumer.png').convert('RGB'))for k in paths};z=np.load(D/'held-common-private.npz')
assert all(sha(D/f'{k}-consumer.png')==rec[k]['actualPNG'] for k in paths)
assert all(rec[k]['cameras']==rec['source']['cameras'] and rec[k]['allClips']==rec['source']['allClips'] for k in paths)
assert all(rec[k]['geometry'][v]==rec['A']['geometry'][v] for k in 'BC' for v in ('position','normal','skinIndex','skinWeight','uv','index'))
assert rec['B']['geometry']['uv1']==rec['C']['geometry']['uv1']
assert rec['A']['motion']==rec['B']['motion']==rec['C']['motion']
assert all(rec[k]['sha']==fr['actualArms'][k]['sha256']for k in 'ABC')
rows=[]
for i,r in enumerate(e['heldRows']):
 key=r['view'];row=i//4;col=i%4;safe=z[key];assert harr(safe)==r['paintedCommonMaskSHA'];src=ims['source'][row*512:(row+1)*512,col*512:(col+1)*512].astype(float);r0={'view':key,'pixelCount':int(safe.sum()),'actualOrdinaryRGB':{}}
 for k in 'ABC':
  p=ims[k][row*512:(row+1)*512,col*512:(col+1)*512].astype(float);diff=np.abs(src[safe]-p[safe]);r0['actualOrdinaryRGB'][k]={'MAE255':float(diff.mean()),'p95PixelMAE255':float(np.percentile(diff.mean(1),95))}
 rows.append(r0)
mean={k:float(np.average([r['actualOrdinaryRGB'][k]['MAE255']for r in rows],weights=[r['pixelCount']for r in rows]))for k in 'ABC'}
print('consumer RGB',mean)
# Selected identical source/actual ordinary views, no visual manipulation other than same resize.
W=340;gap=30;labels=['Held close +26°','Held close -38°','Held close +115°','Held groom rear -145°']
select=[(1,0),(1,1),(1,2),(0,3)]
h=90+4*(W+gap)+70;out=Image.new('RGB',(4*W,h),'#f9f7f1');d=ImageDraw.Draw(out)
font=lambda s:ImageFont.load_default(size=s)
d.text((10,7),'Pilot actual identical low geometry · 1024 x 1024 hair atlases',font=font(27),fill='#18344e')
for i,lab in enumerate(labels):d.text((i*W+10,50),lab,font=font(18),fill='#18344e')
arms=['Actual high source (2048 x 2048 texture)','A · inherited UV / downsample','B · new area+screen atlas / same correspondence','C · same B atlas + actual local 3D transfer']
for r,k in enumerate(paths):
 y=90+r*(W+gap);d.text((10,y+2),arms[r],font=font(19),fill='#18344e')
 for c,(rr,cc) in enumerate(select):
  q=Image.fromarray(ims[k][rr*512:(rr+1)*512,cc*512:(cc+1)*512]).resize((W,W),Image.Resampling.LANCZOS)
  out.paste(q,(c*W,y+gap))
d.text((10,h-62),'True GLTFLoader native materials, fixed cameras/light. Source art remains unaccepted; not a hair-shape upgrade.',font=font(17),fill='#18344e')
d.text((10,h-36),f"Actual held common-chart albedo MAE A {e['aggregateCommonPxWeighted']['A']['albedoChannelMAE255']:.4f} / B {e['aggregateCommonPxWeighted']['B']['albedoChannelMAE255']:.4f} / C {e['aggregateCommonPxWeighted']['C']['albedoChannelMAE255']:.4f} (0-255).",font=font(17),fill='#18344e')
out.save(D/'actual-comparison.jpg',quality=91,subsampling=0)
# Actual cropped bangs (same existing rendering, never regenerate or alter source) and source-pixel color difference diagnosis.
out=Image.new('RGB',(4*W,440),'#f9f7f1');d=ImageDraw.Draw(out)
d.text((8,8),'Same actual held +26° close-up: fringe and highlight edge',font=font(24),fill='#18344e')
for i,k in enumerate(paths):
 tile=Image.fromarray(ims[k][512:1024,0:512]).crop((86,36,430,300)).resize((W,300),Image.Resampling.LANCZOS)
 out.paste(tile,(i*W,67));d.text((i*W+10,42),arms[i],font=font(15),fill='#18344e')
d.text((8,388),'A/B/C geometry and all skin bindings are byte-identical. Absolute colour changes are very small.',font=font(17),fill='#18344e')
out.save(D/'actual-closeup.jpg',quality=93,subsampling=0)
# Atlas chart diagrams, not raw texture maps.
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
lay=np.load(D/'atlas-layout-private.npz');f=json.loads((D/'target-freeze.json').read_text());b=json.loads((D/'bake-result.json').read_text());areas=lay['area'];vis=lay['visibility']
fig,axes=plt.subplots(1,2,figsize=(10,5),dpi=140)
for ax,lab in zip(axes,['A — inherited atlas (1024 x 1024)','B/C — area + training visibility atlas (1024 x 1024)']):
 ax.set_xlim(0,1024);ax.set_ylim(1024,0);ax.set_aspect('equal');ax.set_title(lab);ax.set_facecolor('#eee')
 for i,x in enumerate(f['islands']):
  if ax is axes[0]:
   lo,hi=np.array(x['uvBounds'])*1024
   if x['painted']:xx,yy=lo-.25;ww,hh=hi-lo+.5
   else:xx,yy=lo-1;ww=hh=2
  else:xx,yy,ww,hh=lay['rect'][i]
  color=plt.cm.viridis(np.sqrt(vis[i]/max(vis))) if x['painted'] else '#b8b8b8'
  ax.add_patch(Rectangle((xx,yy),ww,hh,facecolor=color,edgecolor='#1f2333',linewidth=.35))
  if x['painted']and ww>30 and hh>60:ax.text(xx+ww/2,yy+hh/2,str(i),ha='center',va='center',fontsize=5,color='white')
 ax.set_xticks([]);ax.set_yticks([])
fig.suptitle('Actual original 51 painted ribbons + 25 deliberate constant swatches',fontsize=13)
fig.text(.5,.01,'Higher training-screen visibility = brighter. Rectangle diagrams represent actual native UV layout, not texture copies.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.04,1,.94));fig.savefig(D/'atlas-layout-diagram.png');plt.close(fig)
out={'scope':'Actual same fixed standard GLTFLoader native PBR screenshots; no shader substitution. CPU common chart mask used as same conservative held pixel support; geometry source vs low differs, absolute PBR metric includes that change and source shading. A/B/C geometry/motion identical; ordinary RGB diagnostic not predeclared albedo decision metric.','actualScreenshots':{k:{'pngSHA256':rec[k]['actualPNG'],'decodedGLBSHA':rec[k]['sha'],'nativeTextureDimensions':rec[k]['materialMapSize'],'nativeHairV':rec[k]['hairV'],'nativeHairT':rec[k]['hairT'],'nativeSkinJointCount':rec[k]['skinJoints'],'consumerReceiptSHA256':sha(D/f'{k}-consumer.png.json')}for k in paths},'sameActualCameras':True,'sameNativeClipRoster':True,'sameABCNativePositionNormalWeightsAndIndex':True,'sameABCActualMotion':True,'rows':rows,'PBRweightedMAE255':mean,'figures':{k:sha(D/k)for k in ('actual-comparison.jpg','actual-closeup.jpg','atlas-layout-diagram.png')}}
(D/'consumer-evaluation.json').write_text(json.dumps(out,indent=2)+'\n')
print(out['figures'])
