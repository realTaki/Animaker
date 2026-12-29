"""Source-only real Sick original control convention comparison; selected VRC target shape displacement values not read."""
from pathlib import Path
import sys,json,zipfile,hashlib,collections,numpy as np
from PIL import Image,ImageDraw,ImageFont
import os
R=Path(os.environ['ANIMAKE_Q4E11_REPO']);S=Path(os.environ['ANIMAKE_Q4E11_SRC']);sys.path[:0]=[str(Path(__file__).resolve().parent),os.environ['ANIMAKE_Q4E11_DEPS'],str(R)]
from donor_probe import FBX,text
from alpha_model import Head,composite_fast
D=Path(__file__).resolve().parent;Z=S/'private/Sick_v1.1.zip';sha=lambda x:hashlib.sha256(x).hexdigest()
MAP={'blink':{'target':'vrc_blink','A':['eyeBlinkLeft','eyeBlinkRight'],'B':['Eye_Blink_L','Eye_Blink_R']},'up':{'target':'vrc_lookup','A':['eyeLookUpLeft','eyeLookUpRight'],'B':['Eye_LookUp_L','Eye_LookUp_R']},'down':{'target':'vrc_lookdown','A':['eyeLookDownLeft','eyeLookDownRight'],'B':['Eye_LookDown_L','Eye_LookDown_R']}}
with zipfile.ZipFile(Z)as z:raw=z.read(next(n for n in z.namelist()if n.endswith('/Sick.fbx')))
fb=FBX(raw);objs={int(x.props[0]):x for x in fb.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list)
for c in fb.tree('Connections').kids:
 if c.name=='C'and len(c.props)>=3 and isinstance(c.props[1],int)and isinstance(c.props[2],int):ch[c.props[2]].append(c.props[1])
body=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])=='Body');geo=next(objs[i]for i in ch[body.props[0]]if objs[i].name=='Geometry'and text(objs[i].props[2])=='Mesh')
allkeys={v['target']for v in MAP.values()}|{x for v in MAP.values()for arm in ('A','B')for x in v[arm]};meta={}
for j in ch[geo.props[0]]:
 if objs[j].name!='Deformer'or text(objs[j].props[2])!='BlendShape':continue
 for i in ch[j]:
  if objs[i].name!='Deformer'or text(objs[i].props[1])not in allkeys:continue
  q=next(objs[x]for x in ch[i]if objs[x].name=='Geometry');ix=q.value('Indexes')
  meta[text(objs[i].props[1])]={'sourceActualSparseRows':len(ix),'actualSourceSparseIDSHA':sha(np.asarray(ix,dtype='<i8').tobytes()),'actualSourceFullWeightsAll100':bool(np.all(np.asarray(objs[i].value('FullWeights'))==100))}
h=Head();g=h.g;rows={};neutral={y:composite_fast(h.fragments(h.P,y,384))for y in (0,35)}
board=Image.new('RGB',(4*310+16,68+3*345),'#edf1f6');d=ImageDraw.Draw(board);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s);d.text((8,8),'Actual original Sick native input key conventions — individual left controls only',font=font(22),fill='#263849')
for j,x in enumerate(('0° ARKit author key','0° custom author key','+35° ARKit author key','+35° custom author key')):d.text((9+j*310,43),x,font=font(16),fill='#263849')
for i,(state,v)in enumerate(MAP.items()):
 rec={};y0=68+i*345;d.text((9,y0),f'{state}: actual known input source controls {v["A"][0]} / {v["B"][0]}',font=font(15),fill='#263849')
 for arm in ('A','B'):
  a,b=(g['shapes'][k]for k in v[arm]);active=np.linalg.norm(a,axis=1)>1e-9;active2=np.linalg.norm(b,axis=1)>1e-9;over=active&active2
  rec[arm]={'nativeActualKnownInputActiveRows':[int(active.sum()),int(active2.sum())],'actualKnownInputMaxDeltaMM':[float(np.linalg.norm(a,axis=1).max()*1000),float(np.linalg.norm(b,axis=1).max()*1000)],'actualKnownInputOverlapRows':int(over.sum()),'actualKnownInputOverlapDifferenceMaxMM':float(np.linalg.norm(a[over]-b[over],axis=1).max()*1000)if over.any()else 0.,'actualKnownInputDeltaSHA':[sha(a.tobytes()),sha(b.tobytes())]}
 dif=[];vis={}
 for k0,k1 in zip(v['A'],v['B']):
  z=np.linalg.norm(g['shapes'][k0]-g['shapes'][k1],axis=1)*1000
  dif.append({'actualInputSameSideDifferenceMaxMM':float(z.max()),'actualInputRowsDifferenceGT.1MM':int((z>.1).sum()),'actualInputExactEqual':bool(np.array_equal(g['shapes'][k0],g['shapes'][k1]))})
 for j,y in enumerate((0,35)):
  a=composite_fast(h.fragments(h.P+g['shapes'][v['A'][0]],y,384));b=composite_fast(h.fragments(h.P+g['shapes'][v['B'][0]],y,384))
  vis[str(y)]={'actualInputOrdinaryRGBMismatchGT4':int((np.max(abs(a.astype(np.int16)-b.astype(np.int16)),axis=2)>4).sum()),'actualARKInputChangeGT4':int((np.max(abs(a.astype(np.int16)-neutral[y].astype(np.int16)),axis=2)>4).sum()),'actualCustomInputChangeGT4':int((np.max(abs(b.astype(np.int16)-neutral[y].astype(np.int16)),axis=2)>4).sum())}
  for k,x in enumerate((a,b)):board.paste(Image.fromarray(x).resize((300,300),Image.Resampling.LANCZOS),(9+(2*j+k)*310,y0+22))
 rows[state]={'knownSourceInputGeometry':rec,'actualARKVersusCustomIndividualSourceDifference':dif,'actualSourceKnownIndividualInputOrdinaryViews':vis,'actualHiddenVRCSourceShapeMetadataOnly':meta[v['target']]}
p=D/'actual-source-input-convention-board.jpg';board.save(p,quality=92)
out={'actualOriginalSourceFBXSHA':sha(raw),'actualOriginalSourceArchiveSHA':sha(Z.read_bytes()),'actualSourceTextureSHA':h.atlasSHA,'actualSourceBodyVAndT':[len(h.P),len(h.I)],'actualNativeSourceRendererDeveloperAlphaScope':'Actual native source original RGB/alpha diagnostic prior Q10/e13 source alpha composite, no Unity engine parity. Same known actual single individual native control inputs.','knownActualSourceInputConventions':rows,'actualSourceMetadataAll':meta,'actualInputSourceBoardSHA':sha(p.read_bytes()),'scope':'Actual selected standard ARKit vs source creator custom native original shape controls known input only. Selected source actual VRC bilateral native target shape displacement fields not accessed or rendered; no candidate or composite target created.'}
(D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print('SHA',sha((D/'source-qualification.json').read_bytes()));print(json.dumps(rows,indent=2))
