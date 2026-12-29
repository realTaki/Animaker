"""Presentation-only actual frozen consumer crops/metrics and true physical source pair wire, no gate change."""
from source import *
from PIL import Image,ImageDraw,ImageFont
r=J(D/'result.json');b=J(D/'held-render/receipt.json');records={x['id']:x for x in b['records']};arms=('F32','U8','U16')
P=22
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def T(draw,xy,s,n=18,strong=False,color='#1c2b39'):draw.text(xy,str(s),font=ImageFont.truetype(bold if strong else font,n),fill=color)
def frame(role,arm,case,mode='color'):
 return Image.fromarray(np.load(D/'held-render'/f'{role}-{arm}-{case}.npz')[mode][:,:,:3])
def roi_image(im,n):return im.resize((n,n),Image.Resampling.LANCZOS)
def table(role,arm):
 v=r['roles'][role];s=v['actualCandidateStorage'].get(arm);cases=[x['arms'][arm]for x in v['actualCaseRows']]
 return {'max':max(x['actualRawWorldErrorMm']['max']for x in cases),'p95':max(x['actualRawWorldErrorMm']['P95']for x in cases),'normal':max(x['actualDirectCornerNormalError']['maxDegrees']for x in cases),'new':sum(x['actualSourceRelativeNewPairCount']for x in cases),'minIoU':min(x['actualImage']['maskIoU']for x in cases),'size':s['actualWholeSavedBytes']if s else 0,'weight':s['actualWeightBytes']if s else r['roles'][role]['actualCandidateStorage']['U8']['actualOriginalWeightBytes']}
# A compact presentation of actual fixed-camera Combined pose and quantitative all-seven case metrics.
n=288;gap=8;W=3*(n+gap)+2*P;H=2*(n+130)+140
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a)
T(d,(P,14),'Native skin weights: 32 vs 8 vs 16 bits',35,True);T(d,(P,56),'Same actual source mesh, bone identities, skin support and motion.',22)
for i,role in enumerate(('PC','Mobile')):
 y=104+i*(n+130);T(d,(P,y),f"{role}  •  {SIZE[role][2]:,} true original triangles / 7 native states",23,True)
 for j,arm in enumerate(arms):
  x=P+j*(n+gap);s=table(role,arm);T(d,(x,y+34),arm,20,True)
  a.paste(roi_image(frame(role,arm,'COMBINED'),n),(x,y+58))
  T(d,(x,y+n+62),f"W stream {s['weight']:,} B; save {s['size']:,} B (GLB)",14,True)
  T(d,(x,y+n+82),f"All states: max {s['max']:.5g} mm; P95 {s['p95']:.5g}",14)
  T(d,(x,y+n+102),f"New contacts {s['new']}; min mask {s['minIoU']:.5f}",14,strong=True,color='#a4382e'if s['new'] else '#225d46')
s='Strict '+ ' | '.join(f"{a} {r['perPrecisionGates'][a]['passed']}/{r['perPrecisionGates'][a]['total']}"for a in ('U8','U16'))+'    Original native source inherited contacts retained separately.'
T(d,(P,H-40),s,20,True)
a.save(D/'actual-weight-precision-compact.jpg',quality=96,subsampling=0)
# Actual color all cases; images are not in-place compositing. 
n=177;W=7*(n+6)+2*P;H=6*(n+34)+132
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a);T(d,(P,12),'Actual 42 native GLTFLoader color frames: complete fixed state roster',32,True);T(d,(P,53),'Repeated real source geometry with only standard normalized skin-weight storage changed (support held exact).',20)
for i,role in enumerate(('PC','Mobile')):
 for j,arm in enumerate(arms):
  y=95+(3*i+j)*(n+34)
  for k,c in enumerate(cfg()['cases']):
   x=P+k*(n+6);T(d,(x,y),f"{role} {arm} / {c['id']}",12,True)
   a.paste(roi_image(frame(role,arm,c['id']),n),(x,y+20))
T(d,(P,H-24),'Actual source material/color, fixed native shapes and camera per state. No GPU speed or continuous collision claim.',16)
a.save(D/'actual-weight-precision-all.jpg',quality=94,subsampling=0)
# Choose already evaluated worst actual physical witness for display, not candidate selection.
def project(role,arm,c,P3):
 cam=records[f'{role}-{arm}-{c}']['actualCamera'];q=P3-np.asarray(cam['target']);s=cfg()['res'];vec=np.column_stack((q@np.asarray(cam['right']),-q@np.asarray(cam['up'])))/cam['spanM']*s+s/2
 return vec
n=270;W=3*(n+8)+2*P;H=2*(n+119)+132;a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a)
T(d,(P,12),'Actual worst local deviation: true native witness',31,True)
T(d,(P,50),'Stock normal crops, same native vertex projected on all three actual captures.',19)
witness=[]
for i,role in enumerate(('PC','Mobile')):
 rows=r['roles'][role]['actualCaseRows'];p,z=source(role)
 # Prefer actual novel U8 or U16 strict pair, choose most novel; otherwise peak U8 displacement.
 novel=[(row['arms'][arm]['actualSourceRelativeNewPairCount'],row,arm)for row in rows for arm in ('U8','U16')]
 new,rr,chosen=max(novel,key=lambda t:t[0])
 if new:
  pair=rr['arms'][chosen]['actualFirstNewOriginalFacePairs'][0];faces=z['F'][pair];ids=np.unique(faces)
 else:
  rr=max(rows,key=lambda x:x['arms']['U8']['actualPhysicalWorldErrorMm']['max']);chosen='U8';pair=None;ix=rr['arms'][chosen]['actualWorstPhysicalSourceVertexID'];ids=np.asarray([ix])
 c=rr['case']['id'];p0=np.load(D/'private-evaluation'/f'{role}-F32-{c}.npz')['worldPhysical'];pts=project(role,'F32',c,p0[ids]);ct=pts.mean(0);span=max(32,int(np.ceil(np.abs(pts-ct).max()*2+12)))
 span=min(128,span);lo=np.round(ct-span/2).astype(int);lo=np.clip(lo,0,cfg()['res']-span);box=tuple(int(x)for x in [lo[0],lo[1],lo[0]+span,lo[1]+span]);y=90+i*(n+119)
 T(d,(P,y),f"{role} / {c}    "+(f"new strict pair {pair[0]} / {pair[1]} in {chosen}"if pair else f"native vertex {ix}: largest U8 position error"),21,True)
 for j,arm in enumerate(arms):
  x=P+j*(n+8);T(d,(x,y+33),arm,19,True)
  im=frame(role,arm,c,'normal').crop(box).resize((n,n),Image.Resampling.NEAREST);dd=ImageDraw.Draw(im)
  pp=np.load(D/'private-evaluation'/f'{role}-{arm}-{c}.npz')['worldPhysical'];pp2=(project(role,arm,c,pp)-lo)*n/span
  if pair:
   for f,col in zip(faces,['#ef4139','#38ffba']):
    xy=[tuple(v)for v in pp2[f]];dd.line(xy+[xy[0]],fill=col,width=2)
  else:
   s=tuple(pp2[ids[0]]);dd.ellipse((s[0]-4,s[1]-4,s[0]+4,s[1]+4),outline='#ef4139',width=2)
  a.paste(im,(x,y+57));a0=rr['arms'][arm]
  T(d,(x,y+n+61),f"max {a0['actualPhysicalWorldErrorMm']['max']:.5f} mm; +{a0['actualSourceRelativeNewPairCount']} strict pairs",14,True)
  T(d,(x,y+n+81),f"N max {a0['actualDirectCornerNormalError']['maxDegrees']:.5g}° / {rr['arms'][chosen]['actualWorstPhysicalVertexDominantOriginalJointName']}",14)
 witness.append({'role':role,'case':c,'chosenForDisplay':chosen,'actualOriginalFacePair':pair,'actualSourcePhysicalVertexID':None if pair else ix,'fixedActualCrop':box,'note':'Post-result illustrative witness; not evaluation or selection. Same actual camera, projected triangle edges may be occluded.'})
T(d,(P,H-27),'Red dot = same original vertex. Ordinary mesh-normal diagnostic; zero added strict pairs in every case.',16)
a.save(D/'actual-weight-precision-witness.jpg',quality=96,subsampling=0);assert J(D/'board-witness.json')==json.loads(json.dumps(witness))
