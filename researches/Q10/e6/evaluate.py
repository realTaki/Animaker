"""Score the frozen actual native runtime PNGs; no fitting or rerendering."""
import argparse,hashlib,json,math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).resolve().parent
cfg=json.loads((D/'protocol.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();R=a.run
actual=json.loads((R/'result.json').read_text());inp=json.loads((R/'inputs.json').read_text());br=json.loads((R/'browser-receipt.json').read_text());F=R/'frames'
assert not actual['errors'] and br['completed']; assert actual['runtime']['three']=='179'
rows={(r['mode'],r['name']):r for r in actual['results']}; assert len(rows)==10
imgs={}
def read(x):
 if x['name'] not in imgs:
  f=F/x['name'];assert sha(f)==x['sha256'];im=np.asarray(Image.open(f).convert('RGB'));assert im.shape==(cfg['camera']['height'],cfg['camera']['width'],3);imgs[x['name']]=im
 return imgs[x['name']]
def pose(r,i):return r['poses'][i]
def idm(r,i):
 img=read(pose(r,i)['mask']).astype(np.int16);return [np.max(np.abs(img-c),2)<=2 for c in [[255,32,32],[32,255,32]]]
def stats(u,v,mask):
 assert mask.sum()>0;dd=np.abs(u.astype(np.int16)-v.astype(np.int16))[mask];return {'pixels':int(mask.sum()),'changedAny':int((dd.max(1)>0).sum()),'changedGE3_fraction':float((dd.max(1)>=3).mean()),'MAE_channel_255':float(dd.mean()),'max':int(dd.max())}
def active(r):return r['changedGE3_fraction']>.01 and r['MAE_channel_255']>=.1
base=rows['core','base'];allsha=[];material_ok=True;geom_ok=True
for (mode,v),r in rows.items():
 assert r['inputSHA256']==inp['variants'][v]['sha256']; assert r['clipNames']==base['clipNames'];assert r['clipTracks']==cfg['sourceClipChannels'];
 for i,m in enumerate(r['material']):
  material_ok &= bool(m['skin'] and (m['officialMToon'] if mode=='mtoon' else m['constructor']=='MeshStandardMaterial' and not m['officialMToon']));
  if mode=='mtoon' and i<2:material_ok &= bool(len(m['outline'])==1 and m['outline'][0]['isOutline'] and len(m['groups'])==2)
 for i,q in enumerate(r['poses']):
  b=pose(base,i);geom_ok &= q['world']==b['world'] and np.array_equal(read(q['mask']),read(b['mask']));m=idm(base,i);geom_ok &= all(x.sum()>0 for x in m);allsha.append({'mode':mode,'variant':v,'frame':q['frame'],'poseWorldEqual':q['world']==b['world'],'maskSHA':q['mask']['sha256']})
 # Verify every actual frame in receipt before scoring/archival, including nonprimary full-context and head-toggle outputs.
 for q in r['poses']:
  for k,x in q.items():
   if k in ('mask','outline','fullOff','fullOn'):read(x)
   if k=='images':
    for x in q[k].values():read(x)
 for k,x in r['secondary'].items():
  if isinstance(x,dict):read(x)
metrics=[]
for mode in cfg['loaders']:
 for v in cfg['variants'][1:]:
  for i,frame in enumerate(cfg['poseFrames30Hz']):
   mask=np.logical_or(*idm(base,i));b=pose(rows[mode,'base'],i);r=pose(rows[mode,v],i)
   for l in range(len(cfg['lights'])):
    k='l'+str(l);metrics.append({'mode':mode,'variant':v,'frame':frame,'light':l,**stats(read(b['images'][k]),read(r['images'][k]),mask)})
normal_pass=all(any(active(x) for x in metrics if x['mode']==mode and x['variant']=='normal' and x['frame']==frame) for mode in cfg['loaders'] for frame in cfg['poseFrames30Hz'])
orm_pass=all(any(active(x) for x in metrics if x['mode']=='core' and x['variant']==v and x['frame']==frame) for v in ['ormR','ormG','ormB'] for frame in cfg['poseFrames30Hz'])
mtoon_gb=all(x['max']==0 for x in metrics if x['mode']=='mtoon' and x['variant'] in ['ormG','ormB'])
def srgb(c):return np.round(255*np.where(np.array(c)<=.0031308,np.array(c)*12.92,1.055*np.power(c,1/2.4)-.055)).astype(np.int16)
colors=[srgb(c) for c in cfg['outlineColorsLinear']];outline=[]
for i,frame in enumerate(cfg['poseFrames30Hz']):
 q=pose(rows['mtoon','base'],i);off=read(q['images']['l0']).astype(np.int16);on=read(q['outline']).astype(np.int16);changed=np.any(off!=on,2);f0=read(q['fullOff']).astype(np.int16);f1=read(q['fullOn']).astype(np.int16);fc=np.any(f0!=f1,2);masks=idm(base,i)
 for k,(color,m) in enumerate(zip(colors,masks)):
  c=changed&(np.max(np.abs(on-color),2)<=4);cf=fc&(np.max(np.abs(f1-color),2)<=4);boundary=m^binary_erosion(m);dist=distance_transform_edt(~boundary);count=int(c.sum());outline.append({'frame':frame,'slot':cfg['mapMaterials'][k],'expected_srgb':color.tolist(),'isolated_pixels':count,'near_boundary_fraction':float((c&(dist<=6)).sum()/max(count,1)),'full_context_pixels':int(cf.sum()),'offDrawTriangles':q['images']['l0']['triangles'],'onDrawTriangles':q['outline']['triangles'],'offDrawCalls':q['images']['l0']['calls'],'onDrawCalls':q['outline']['calls']})
outline_pass=all(x['isolated_pixels']>10 and x['near_boundary_fraction']>=.90 for x in outline)
head=[]
for mode in cfg['loaders']:
 s=rows[mode,'base']['secondary'];u,v=read(s['headDefault']),read(s['headToggle']);bg=np.array([236,233,229]);m=np.any(u!=bg,2)|np.any(v!=bg,2);head.append({'mode':mode,'originalFlag':s['headOriginalFlag'],'sourceColorRows':s['headColorRows'],**stats(u,v,m)})
gates={'exact_source_geometry_and_native_pose':bool(geom_ok and all(x['geometryAndSceneValueExact'] and x['sourceClipExact'] for x in inp['variants'].values())), 'official_runtime_loading':bool(material_ok and not actual['errors']), 'normal_channel':bool(normal_pass),'pbr_orm_channel_separation':bool(orm_pass),'mtoon_metal_roughness_nonactivation':bool(mtoon_gb),'per_material_outline':bool(outline_pass)}
result={'sourceSHA256':cfg['sourceSHA256'],'actual_run_SHA256':sha(R/'result.json'),'input_receipt_SHA256':sha(R/'inputs.json'),'runtime':actual['runtime'],'browser':br['browser'],'gates':gates,'strictPassed':sum(gates.values()),'strictTotal':len(gates),'strictVerdict':'pass'if all(gates.values())else'reject','channel_metrics':metrics,'outline_metrics':outline,'head_vertex_color_diagnostic':head,'actual_geometry_readback':allsha,'actual_frame_count':len(imgs),'render_seconds':br['elapsedS'],'scope':cfg['scope']};
# Compose actual image panels, no re-render or fabricated image. Focus the selected actual hair pair and full pose context.
fontfile='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';font=lambda s:ImageFont.truetype(fontfile,s);W=cfg['camera']['width']; H=cfg['camera']['height']; thumbW=300;thumbH=350;Hgap=35;frames=cfg['poseFrames30Hz'];im=Image.new('RGB',(thumbW*len(frames),92+4*(thumbH+Hgap)+30),'#f8f6f0');dr=ImageDraw.Draw(im);dr.text((10,7),'Actual native Willow • MToon runtime vs standard PBR',font=font(24),fill='#15283a');dr.text((10,39),f'Official material extension | unchanged skin/clip | {result["strictPassed"]}/{result["strictTotal"]} gates | diagnostic colors, not art',font=font(15),fill='#15283a')
for i,frame in enumerate(frames):
 dr.text((i*thumbW+8,68),f'Native frame {frame:02} · {frame/30:.3f}s',font=font(16),fill='#15283a')
 for j,(lab,q,k) in enumerate([('Core PBR, existing whole model',pose(rows['core','base'],i),'fullOff'),('Official MToon, same model',pose(rows['mtoon','base'],i),'fullOn'),('MToon, isolated true hair locks',pose(rows['mtoon','base'],i),'outline'),('MToon, normal probe, no ink',pose(rows['mtoon','normal'],i),'images')]):
  y=92+j*(thumbH+Hgap);dr.text((i*thumbW+8,y+3),lab,font=font(14),fill='#15283a');data=read(q[k] if k!='images'else q[k]['l0']);im.paste(Image.fromarray(data).resize((thumbW,thumbH),Image.Resampling.LANCZOS),(i*thumbW,y+Hgap))
dr.text((8,im.height-24),'Per-material colors only on two actual weighted locks. Real native pose samples; not a full VRM avatar.',font=font(14),fill='#15283a');im.save(R/'actual-runtime-comparison.jpg',quality=90,subsampling=0)
# Compact channel and vertex-color visual: fixed pose 23 and light 0, two exact loaders.
ww=210;hh=245;names=['base','ormR','ormG','ormB','normal'];im=Image.new('RGB',(ww*len(names),76+2*(hh+32)+32+4*hh//3),'#f8f6f0');dr=ImageDraw.Draw(im);dr.text((8,5),'Actual texture-channel perturbations on the same hair geometry',font=font(21),fill='#15283a');dr.text((8,34),'Frame 23, fixed left light. Each map changes only the indicated channel.',font=font(15),fill='#15283a')
for j,mode in enumerate(cfg['loaders']):
 for i,v in enumerate(names):
  q=pose(rows[mode,v],1);y=76+j*(hh+32);dr.text((i*ww+8,y+3),mode+' '+v,font=font(14),fill='#15283a');im.paste(Image.fromarray(read(q['images']['l0'])).resize((ww,hh),Image.Resampling.LANCZOS),(i*ww,y+32))
y=76+2*(hh+32);dr.text((8,y+4),'Actual head COLOR_0: default vs nonportable vertex-color toggle',font=font(17),fill='#15283a')
for i,(mode,key) in enumerate([(a,b)for a in cfg['loaders']for b in ['headDefault','headToggle']]):
 x=i*ww;dr.text((x+8,y+29),mode+' '+key.replace('head',''),font=font(14),fill='#15283a');im.paste(Image.fromarray(read(rows[mode,'base']['secondary'][key])).resize((ww,hh),Image.Resampling.LANCZOS),(x,y+50))
im.save(R/'actual-channel-comparison.jpg',quality=90,subsampling=0)
result['boards']={f:sha(R/f) for f in ['actual-runtime-comparison.jpg','actual-channel-comparison.jpg']};(R/'evaluated.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'gates':gates,'frames':len(imgs),'outline':outline,'head':head,'boards':result['boards']},indent=2))
