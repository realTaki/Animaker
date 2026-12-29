"""Actual source independent evaluation after matched file freeze. No geometry alteration or normal convention claim."""
from source import *
from bank import Bank
from base.qa.render_views import Camera,raster,clay
from base.qa.strict_crossing_gate import exact
from PIL import Image,ImageDraw,ImageFont
import subprocess,time
CASES_EVAL={'Akane':(('F00_blink.anim',0.),('F12_HACHU.anim',0.)),'Sick':(('FaceEmote_Emote 04.anim',0.),('Blink_Enable.anim',3.057),('Blink_Enable.anim',3.207),('Blink_Enable.anim',3.547),('Blink_Enable.anim',5.603),('Blink_Enable.anim',8.931))}
COW={'Akane':('blink','EYE_close'),'Sick':('eyeBlinkLeft','eyeBlinkRight')}
YAWS=(-35,35);RES=512
def native_pose(s,names,weights):
 # Actual original dense source reference, original native channel order.
 p=s['P'].copy()
 for k,w in zip(names,weights):
  if w!=0:p+=s['native']['shapes'][k]*w
 return p
def bank_pose(s,r,weights):
 p=s['P'].copy()
 for i,w in enumerate(weights):
  if w!=0:
   q,b,fw=r.get(i);p+=pos_delta(s,q,b)*w
 return p
def physical(P,F,sel):
 z=P[F];area=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1)
 return {'strict':set(map(tuple,exact(P,F,sel).tolist())) if sel.any() else set(),'degenerate':set(map(int,np.flatnonzero((area<=1e-14)&sel)))}
def image(P,T,C):
 h,b,d=raster(C(P),T,C.size,one_sided=False);im=clay(P,T,h,C);return im,h,d
def cow(s,r,names):
 a,b=names;i,j=r.lookup[a],r.lookup[b];before=[r.row_digest(k)for k in range(len(r.rows))];same=[k for k,x in enumerate(r.rows) if x['fieldRefs']==r.rows[i]['fieldRefs']]
 # The native untouched original real alternate source payload is selected before build, never a synthetic data target.
 r.detach_and_replace_actual(i,j);after=[r.row_digest(k)for k in range(len(r.rows))];chg=[k for k,z in enumerate(zip(before,after))if z[0]!=z[1]]
 assert chg==[i] and after[i][1:]==before[j][1:] and all(after[k]==before[k]for k in same if k!=i)
 r.restore(i);ok=all(r.row_digest(k)==before[k]for k in range(len(r.rows)))
 return {'nativeAliasSlot':a,'samePhysicalPayloadSiblingNames':[r.names[k]for k in same if k!=i],'replacementActualKnownSourceChannel':b,'changedSlotsOnly':[r.names[k]for k in chg],'restoredAllExact':ok,'noActualGeometryEditedOrEvaluated':True}
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);fd=D/'frozen';fr=json.loads((fd/'freeze.json').read_text());assert fr['protocolSHA']==hf(D/'protocol.md')and fr['noHeldOutputBeforeFreeze'];out=D/'evaluated';out.mkdir(exist_ok=False);rgb=out/'private-rgb';rgb.mkdir();t0=time.monotonic();res={};pan=[]
 for k in CASES:
  s=source(k);assert metadata_summary(s)==json.loads((D/'source-qualification.json').read_text())['sourceCases'][k];banks={};f=fr['actualCandidates'][k]
  for a in ('A','B'):
   p=fd/f'{k}-{a}.bank';assert hf(p)==f[a]['fileSHA'];banks[a]=Bank(p.read_bytes())
  names=[q['name']for q in s['records']];assert all(r.names==names for r in banks.values())
  endpoint={a:0 for a in banks}
  for i,k0 in enumerate(names):
   for a,r in banks.items():
    q,b,w=r.get(i);d=pos_delta(s,q,b)
    assert np.array_equal(d,s['native']['shapes'][k0]);endpoint[a]+=1
  cow0={a:cow(s,z,COW[k])for a,z in banks.items()};assert cow0['B']['samePhysicalPayloadSiblingNames'] and not cow0['A']['samePhysicalPayloadSiblingNames']
  # Actual fixed same source gauge, full underlying known native Body; no image fitting.
  C0=(s['P'].min(0)+s['P'].max(0))/2;span=float(np.ptp(s['P'],axis=0).max()*1.20);cams={y:Camera(C0,span,y,0,(RES,RES))for y in YAWS};rr=[]
  for ci,(clip,time0)in enumerate(CASES_EVAL[k]):
   c=s['clips'][clip]['curves'];w=clip_weights(c,time0,names);p=native_pose(s,names,w);cand={a:bank_pose(s,r,clip_weights(r.header['sourceClipBindings'][clip]['curves'],time0,names))for a,r in banks.items()}
   for a,r in banks.items():assert np.array_equal(clip_weights(r.header['sourceClipBindings'][clip]['curves'],time0,names),w)and np.array_equal(cand[a],p)
   active=np.linalg.norm(p-s['P'],axis=1)>1e-7;sel=active[s['T']].any(1);base=physical(p,s['T'],sel);phys={}
   for a,x in cand.items():
    z=physical(x,s['T'],sel);phys[a]={j:{'source':len(base[j]),'candidate':len(z[j]),'new':len(z[j]-base[j]),'removed':len(base[j]-z[j])}for j in z};assert z==base
   views={}
   for y,cam in cams.items():
    q,h,d=image(p,s['T'],cam);vals={};imgs=[q]
    for a,x in cand.items():
     u,h1,d1=image(x,s['T'],cam);assert np.array_equal(q,u)and np.array_equal(h,h1)and np.array_equal(d,d1);vals[a]={'RGBSHA':ah(u),'ownerSHA':ah(h1),'depthSHA':ah(d1),'exactRGBDepthOwner':True};imgs.append(u)
    for a,im in zip(('source','A','B'),imgs):Image.fromarray(im).save(rgb/f'{k}-{ci}-{y}-{a}.png')
    vals['source']={'RGBSHA':ah(q),'ownerSHA':ah(h),'depthSHA':ah(d),'maskPixels':int((h>=0).sum())};views[str(y)]=vals
    if y==-35:pan.append((k,clip,time0,imgs))
   rr.append({'actualSourceClip':clip,'timeSeconds':time0,'actualIndependentSemanticWeightSHA':ah(w),'actualActiveNativeChannelNames':[n for n,x in zip(names,w)if x!=0],'actualMovedV':int(active.sum()),'actualNativePSHA':ah(p),'candidatePExact':{a:True for a in banks},'actualSelectedPhysicalT':int(sel.sum()),'actualSourcePhysical':{j:len(v)for j,v in base.items()},'physical':phys,'actualHeldViews':views})
   print(k,clip,time0,'actual activeV',int(active.sum()),'source pairs',len(base['strict']),flush=True)
  gain=1-f['B']['fileBytes']/f['A']['fileBytes'];gg={'allOriginalSemanticRecordsAndEncodedBytesExact':all(f[a]['allActualNativeSourceRecordsExact']for a in banks),'allOriginalNativeEndpointsExact':all(v==len(names)for v in endpoint.values()),'independentOriginalClipWeightAndPoseExact':all(all(z['candidatePExact'].values())for z in rr)and sum(z['actualMovedV']>0 for z in rr)>=2 and (k!='Sick' or sum(z['actualMovedV']>0 and z['actualSourceClip']=='Blink_Enable.anim' for z in rr)>=2),'heldActualRenderDepthOwnerExact':all(v[a]['exactRGBDepthOwner']for z in rr for v in z['actualHeldViews'].values()for a in banks),'actualSourceRelativeContactIdentityExact':all(all(v['new']==0 and v['removed']==0 for v in z['physical'][a].values())for z in rr for a in banks),'copyOnWriteSiblingAndRestoreExact':all(v['restoredAllExact']for v in cow0.values()),'actualSerializedSparseBankGainAtLeast5Percent':gain>=.05,'originalSourceArchiveUnchanged':hf(S/'private'/s['spec']['zip'])==s['spec']['archiveSHA']}
  res[k]={'actualNativeEndpointExactCount':endpoint,'actualHeldCases':rr,'copyOnWrite':cow0,'actualArchiveGain':gain,'gates':gg,'pass':all(gg.values())}
 n=210;height=210;board=Image.new('RGB',(3*(n+6)+12,74+len(pan)*(height+38)),'#edf2f7');dd=ImageDraw.Draw(board);font=lambda x:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',x)
 dd.text((6,6),'Actual author poses / same geometry',font=font(20),fill='#25374b')
 for i,a in enumerate(('original source','A separate','B shared payload')):dd.text((6+i*(n+6),41),a,font=font(15),fill='#25374b')
 for j,(k,clip,t,ims)in enumerate(pan):
  y=74+j*(height+38);dd.text((6,y),f'{k} | {clip} | {t:.3f}s',font=font(13),fill='#25374b')
  for i,im in enumerate(ims):board.paste(Image.fromarray(im).resize((n,n),Image.Resampling.LANCZOS),(6+i*(n+6),y+22))
 p=out/'actual-source-pose-board.jpg';board.save(p,quality=91)
 # Source normals are stored as encoded source bytes, not interpreted as additive normal or engine shading.
 s={'actualFreezeSHA':hf(fd/'freeze.json'),'cases':res,'actualQualifiedCases':len(res),'passCount':sum(int(x['pass'])for x in res.values()),'actualBoardSHA':hf(p),'elapsedS':time.monotonic()-t0,'scope':'Known source native sparse author field payload archive only. No semantic label coalescing or normal convention, no source FBX rewrite, GPU memory/Unity/FBX full roundtrip/runtime claim. Source additive geometric diagnostic original authored keys and actual unweighted clip sampling; copy-on-write in-memory storage verification only.'}
 wr(out/'result.json',s);print('actual result',hf(out/'result.json'),[(k,z['actualArchiveGain'],z['pass'])for k,z in res.items()])
if __name__=='__main__':main()
