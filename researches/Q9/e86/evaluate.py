"""Frozen actual paired original vs active precision stock receipts. No render or edits."""
from source import *
from qualify_raw import lock
from quantize import blobs,raw_quant,diff_uv
from copy import deepcopy
import time
def check_decoded(role,arm,row,meta,rdir):
 p=SOURCE[role][0];d,bb,rows,raw,order=inspect(role,p.read_bytes());u=raw[row['accessorID']]
 if arm=='F32':arr=u;de=u;typ='Float32Array';bits=32
 else:
  bits=int(arm[1:]);arr,y=raw_quant(u,bits);de=(y/((1<<bits)-1)).astype('<f4');typ='Uint16Array'if bits==16 else'Uint8Array'
 prefix=f'{role}-{arm}-UV-{row["nodeID"]}'
 br=(rdir/(prefix+'-raw.bin')).read_bytes();bd=(rdir/(prefix+'-decoded.bin')).read_bytes()
 return br==arr.tobytes() and bd==de.tobytes()and meta['rawHash']==H(br)and meta['decodedHash']==H(bd)and meta['rawConstructor']==typ and bool(meta['normalized'])==(bits!=32) and meta['count']==len(u) and meta['itemSize']==2 and meta['rawBytes']==arr.nbytes
def decode_normal(x):
 a=x.astype(float)*2/255-1;n=np.linalg.norm(a,axis=-1);assert np.min(n)>1e-8
 return a/n[...,None]
def ids(a):return a[...,0].astype(int)+256*a[...,1].astype(int)+65536*a[...,2].astype(int)
def gate(x):return bool(x)
if __name__=='__main__':
 lock('prereg.sha256');lock('candidate-freeze.sha256');lock('source-dependencies.sha256')
 q=J(D/'raw-qualification.json');qa=J(D/'qualification.json');c=J(D/'held-config.json');a=J(D/'candidate-receipt.json');rdir=D/'held-render';r=J(rdir/'receipt.json');conf=J(D/'held-render-config.json');g=c['thresholds'];t=time.perf_counter()
 assert len(r['records'])==36 and len({z['id']for z in r['records']})==36
 expected={x+'-'+z['id']for x in c['qualityOrder']for z in c['cases']if z['role']==x.split('-')[0]};assert expected==set(r['actualFrameNPZSHA256'])=={z['id']for z in r['records']}
 assert all(S(rdir/f'{k}.npz')==v for k,v in r['actualFrameNPZSHA256'].items())
 assert all(S(rdir/k)==v for k,v in r['actualLoadedUVFileSHA256'].items())
 assert set(r['inputSHA256'])==set(c['qualityOrder'])
 for x,v in r['inputSHA256'].items():assert S(conf['assets'][x])==v
 rec={x['id']:x for x in r['records']};roleRows={};out={};expectedTextureKeys=['actualTexture','actualNormalScale','actualNormalMapType']
 for role in SOURCE:
  ref=r['roles'][role+'-F32'];srcrows=q['roles'][role]['actualActiveTextureUVRows'];de=qa['roles'][role]['actualLoadedSourceMaterialTextures'];roleRows[role]={}
  assert len(srcrows)==len(ref['activeUV'])==len(de)
  for arm in ('F32','U16','U8'):
   m=r['roles'][role+'-'+arm];ok=all(m[k]==ref[k]for k in ref if k!='activeUV');ma=[]
   for row,x,y,z in zip(srcrows,m['activeUV'],ref['activeUV'],de):
    assert row['nodeID']==x['nodeID']==y['nodeID']==z['nodeID']
    tex=all(x.get(k)==y.get(k)==z.get(k) for k in expectedTextureKeys)
    exact=check_decoded(role,arm,row,x,rdir);ma.append({'nodeID':row['nodeID'],'nodeName':row['nodeName'],'actualLoadedDescriptor':x,'exactRawAndDecodedNormalizedBytes':bool(exact),'exactSourceTextureAndNormalScale':tex})
   roleRows[role][arm]={'actualNativeSceneMetadataExact':ok,'actualActiveUVReadback':ma}
 for arm in ('U16','U8'):
  details=[];supp=Counter()
  for ca in c['cases']:
   role=ca['role'];A0=role+'-F32-'+ca['id'];B0=role+'-'+arm+'-'+ca['id'];ra,rb=rec[A0],rec[B0];assert ra['sourceCase']==rb['sourceCase']==ca and ra['actualCameraTarget']==rb['actualCameraTarget'] and ra['actualExplicitMorphRows']==rb['actualExplicitMorphRows']
   x=np.load(rdir/f'{A0}.npz');y=np.load(rdir/f'{B0}.npz')
   assert set(x.files)==set(y.files)
   wo=np.array_equal(x['world'],y['world']);oo=np.array_equal(x['owner'],y['owner']);pn=bool(np.array_equal(x['plain'],y['plain']))if'plain'in x else None
   ow=ids(x['owner']);co=x['color'][...,:3].astype(int);cb=y['color'][...,:3].astype(int);di=abs(co-cb)
   row={'role':role,'case':ca,'actualWorldExact':wo,'actualOwnerRGBAExact':oo,'actualPlainNormalRGBAExact':pn,'actualWholeColorRGBAExact':bool(np.array_equal(x['color'],y['color'])),'actualActorDrawsExact':ra['actualDraws']==rb['actualDraws'],'actualActiveColorOwners':[]}
   for src in q['roles'][role]['actualActiveTextureUVRows']:
    m=ow==src['nodeID']+1;nn=int(m.sum());v=di[m];eligible=nn>=g['minOwnerPixels']
    z={'nodeID':src['nodeID'],'nodeName':src['nodeName'],'actualVisiblePixels':nn,'qualifiedVisibleOwnerCase':eligible,'actualChangedVisibleRGBPixels':int(np.any(v!=0,axis=-1).sum()),'actualRGBMAE255':float(v.mean())if nn else None,'actualRGBP95Abs255':float(np.percentile(v,95))if nn else None,'actualRGBMaxAbs255':int(v.max())if nn else None}
    if eligible:supp[(role,src['nodeID'])]+=1
    if src['textureKind']=='normal':
     assert nn>=g['minOwnerPixels'];n0=decode_normal(x['mapped'][...,:3][m]);n1=decode_normal(y['mapped'][...,:3][m]);ang=np.rad2deg(np.arccos(np.clip(np.sum(n0*n1,axis=-1),-1,1)));ang[np.all(x['mapped'][...,:3][m]==y['mapped'][...,:3][m],axis=-1)]=0
     z.update(actualMappedNormalRMSDeg=float(np.sqrt(np.mean(ang**2))),actualMappedNormalP95Deg=float(np.percentile(ang,95)),actualMappedNormalMaxDeg=float(ang.max()),actualMappedNormalChangedPixels=int(np.count_nonzero(ang>0)))
    row['actualActiveColorOwners'].append(z)
   details.append(row)
  quant=[x for role in SOURCE for x in a['roles'][role][arm]['actualSelectedRows']]
  rd=[x for role in SOURCE for x in roleRows[role][arm]['actualActiveUVReadback']]
  own=[x for row in details for x in row['actualActiveColorOwners']if x['qualifiedVisibleOwnerCase']];normal=[x for x in own if'actualMappedNormalRMSDeg'in x]
  ck={'G1_exact_unchanged_schema_bytes_and_storage':all(a['roles'][role][arm]['actualOtherSourceJSONExactlyRestored'] and a['roles'][role][arm]['actualAllUnselectedViewsVerifiedByteExact']==a['roles'][role][arm]['actualSourceViewCount']-a['roles'][role][arm]['actualChangedUVViews'] and a['roles'][role][arm]['actualWholeFileBytesSaved']>0 and roleRows[role][arm]['actualNativeSceneMetadataExact']for role in SOURCE)and all(x['actualStandardStrideBytes']==4 and x['zeroPadBytesPerRow']==(2 if arm=='U8'else 0)for x in quant),
      'G2_exact_stock_loaded_UV_and_unchanged_textures':all(x['exactRawAndDecodedNormalizedBytes']and x['exactSourceTextureAndNormalScale']for x in rd)and all(x['exactRawAndDecodedNormalizedBytes']and x['exactSourceTextureAndNormalScale']for role in SOURCE for x in roleRows[role]['F32']['actualActiveUVReadback']),
      'G3_effective_texel_error':all(max(x['actualUVFidelity']['effectiveTexelMaxAbsByAxis'])<=g['maxEffectiveAxisTexelError']for x in quant),
      'G4_no_new_uv_collapse_or_reverse':all(x['actualUVFidelity']['newCollapseCount']<=g['maxNewCollapsedFaces']and x['actualUVFidelity']['newFlipCount']<=g['maxNewFlippedFaces']for x in quant),
      'G5_exact_native_world_owner_plain_normal':all(x['actualWorldExact']and x['actualOwnerRGBAExact']and x['actualPlainNormalRGBAExact']is not False and x['actualActorDrawsExact']for x in details)and all(supp[(role,x['nodeID'])]>0 for role in SOURCE for x in q['roles'][role]['actualActiveTextureUVRows']),
      'G6_held_active_visible_color':all(x['actualRGBMAE255']<=g['maxActiveColorMAE255']and x['actualRGBP95Abs255']<=g['maxActiveColorP95Abs255']for x in own),
      'G7_held_stock_mapped_normal':len(normal)==8 and all(x['actualMappedNormalRMSDeg']<=g['maxMappedNormalRMSDeg']and x['actualMappedNormalP95Deg']<=g['maxMappedNormalP95Deg']for x in normal)}
  print(arm,ck,flush=True)
  out[arm]={'gates':ck,'passed':all(ck.values()),'actualQualifiedVisibleOwnerCaseCount':len(own),'actualTotalVisibleActiveOwnerCaseCount':sum(len(x['actualActiveColorOwners'])for x in details),'actualActiveOwnerRepresentedCases':[{'role':k[0],'nodeID':k[1],'count':v}for k,v in sorted(supp.items())],'actualFixedHeldCases':details,'actualWorstVisibleOwnerRGBMAE255':max(x['actualRGBMAE255']for x in own),'actualWorstVisibleOwnerRGBP95Abs255':max(x['actualRGBP95Abs255']for x in own),'actualWorstMappedNormalRMSDeg':max(x['actualMappedNormalRMSDeg']for x in normal),'actualWorstMappedNormalP95Deg':max(x['actualMappedNormalP95Deg']for x in normal)}
 dump(D/'result.json',{'scope':'Actual source active native texture UV lossy normalized precision, original P/I/rig/non-selected bytes and source images unchanged. Source mapped stock shading reference, not authored perceptual truth. No GPU or texture rewrite.','preregSHA256':S(D/'prereg.sha256'),'candidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'actualStockReceiptSHA256':S(rdir/'receipt.json'),'sourceQualificationSHA256':S(D/'qualification.json'),'actualStockNativeReadback':roleRows,'tiers':out,'actualEvaluationWallSeconds':time.perf_counter()-t})
