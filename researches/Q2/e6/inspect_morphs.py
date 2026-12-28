from pathlib import Path
p=Path(__file__).resolve().parent
# Reuse the actual tested renderer and source reader functions without running the previous board.
exec((p/'study_heads.py').read_text().split('R=[];A=[]')[0])
S=420
res={};faces=[]
board=Image.new('RGB',(S*3,2*(S+72)+58),(30,36,44));d=ImageDraw.Draw(board)
try:
 F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
 T=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',25)
except:F=T=None
d.text((10,12),'Same exact face topology; authored expression morphs',font=T,fill='white')
for i,f in enumerate(['female.vrm','male.vrm']):
 path=p/f;g,b=read_glb(path);n=g['nodes'][0];me=g['meshes'][n['mesh']];pr=me['primitives'];a=[q for q in extract(path)[0] if q['node']=='Face']
 assert all(x==0 for x in n.get('weights',me.get('weights',[])))
 names=a[0]['targetNames'];mats={m['name']:m for m in g['materials']}
 ps=a[0]['sourceP'].copy();ps[:,[0,2]]*=-1
 skinI=np.vstack([q['I'] for q in a if '_SKIN' in q['material']]);skinK=np.unique(skinI);H=np.ptp(ps[skinK,1]);C=(ps[skinK].min(0)+ps[skinK].max(0))/2
 faces.append((ps-C)/H)
 out={};y=58+i*(S+72)
 d.text((12,y+7),'Hinzka / VRoid '+f.split('.')[0]+' | same indices; default neutral weights all zero; source target position + normal deltas at +1',font=F,fill='white')
 for j,expr in enumerate([None,'eyeBlinkLeft','jawOpen']):
  qs=[];mr={}
  for a1,pr1 in zip(a,pr):
   mat=a1['material'];P=a1['sourceP'].copy();N=accessor(g,b,pr1['attributes']['NORMAL']).astype(float)
   if expr:
    k=names.index(expr);target=pr1['targets'][k]
    DP=accessor(g,b,target['POSITION']).astype(float);DN=accessor(g,b,target['NORMAL']).astype(float)
    assert DP.shape==P.shape
    P+=DP;N+=DN;k=np.unique(a1['I']);dist=np.linalg.norm(DP[k],axis=1)
    mr[a1['id']+':'+mat]={'refV':len(k),'moved_gt_1um':int((dist>1e-6).sum()),'maxDisplacementMm':float(dist.max()*1000),'RMSDisplacementMm':float(np.sqrt(np.mean(dist**2))*1000)}
   P[:,[0,2]]*=-1;N[:,[0,2]]*=-1
   col=(205,205,205)
   if 'EyeWhite' in mat:col=(238,238,238)
   elif 'EyeIris' in mat:col=(105,105,105)
   elif 'FaceMouth' in mat:col=(153,153,153)
   if ('_SKIN' in mat or 'EyeWhite' in mat or 'EyeIris' in mat or 'FaceMouth' in mat):
    qs.append(dict(P=P,I=a1['I'],N=N,color=col,two_sided=bool(mats[mat].get('doubleSided',False)),name=mat))
  if expr:out[expr]=mr
  # source native raw rest morph: skin evaluated neutral difference <1.1e-8m separately.
  im=draw(qs,0,C,H,False);board.paste(im,(j*S,y+72))
  d.text((j*S+12,y+38),expr or 'Neutral',font=F,fill='white')
 res[f]={'allDefaultWeightsZero':True,'targets':out,'sourceShapeTargetNames':names}
# Evaluate actual same-ID normalized displacements across both sexes, not raw correspondence export.
delta=np.linalg.norm(faces[0]-faces[1],axis=1)
# skin topology exact already established in previous receipt; any duplicated accessor indices counted once.
res['sameFamilyNormalizedSameVertexIndexDisplacement']={'normalization':'each head skin bounds center + single skin height; physical raw accessor vertices, all shared face vertices incl expression/optical carrier','rawAccessorCount':len(delta),'P50_percent_of_head_height':float(np.median(delta)*100),'P95_percent_of_head_height':float(np.quantile(delta,.95)*100),'max_percent_of_head_height':float(np.max(delta)*100)}
(p/'morph-contract-aggregate.json').write_text(json.dumps(res,indent=2)+'\n')
board.save(p/'actual-vroid-morph-contract.jpg',quality=90)
print('morph receipt',sha(p/'morph-contract-aggregate.json'),'board',sha(p/'actual-vroid-morph-contract.jpg'),res['sameFamilyNormalizedSameVertexIndexDisplacement'])
