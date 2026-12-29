"""Read actual stock source qualification only. No precision candidate or held."""
from source import *
from qualify_raw import lock
import time
lock('qualification-lock.sha256');lock('source-dependencies.sha256')
q=J(D/'raw-qualification.json');c=J(D/'source-render-config.json');r=J(D/'source-render/receipt.json')
assert set(r['inputSHA256'])==set(c['qualityOrder']) and len(r['records'])==len(SOURCE)
for k,h in r['inputSHA256'].items():assert h==SOURCE[k.split('-')[0]][1]
for name,h in r['actualFrameNPZSHA256'].items():assert S(D/'source-render'/f'{name}.npz')==h
for name,h in r['actualLoadedUVFileSHA256'].items():assert S(D/'source-render'/name)==h
rows={}
for role,(p,h,n) in SOURCE.items():
 key=role+'-F32';m=r['roles'][key]
 raw=q['roles'][role];assert raw['actualSourceSHA256']==h and len(raw['actualActiveTextureUVRows'])==len(m['activeUV'])==n
 rr=[a for a in r['records']if a['role']==role];assert len(rr)==1
 a=rr[0];z=np.load(D/'source-render'/f"{a['id']}.npz");im=z['owner'];owners=im[...,0].astype(np.int64)+256*im[...,1].astype(np.int64)+65536*im[...,2].astype(np.int64);vis=[]
 for e,u in zip(raw['actualActiveTextureUVRows'],m['activeUV']):
  assert u['nodeID']==e['nodeID'] and u['rawConstructor']=='Float32Array' and not u['normalized'] and u['count']==e['actualRawVertexCount'] and u['itemSize']==2
  assert u['rawHash']==u['decodedHash']==e['actualOriginalUVRawSHA256']
  assert [u['actualTexture']['imageWidth'],u['actualTexture']['imageHeight']]==e['originalImageWidthHeight'] and u['actualTexture']['channel']==e['uvSet']
  mask=owners==(u['nodeID']+1);nn=int(mask.sum())
  record={'nodeID':e['nodeID'],'nodeName':e['nodeName'],'actualStockSourceVisiblePixels':nn,'sourceLoadedUVAndTextureMatch':True}
  if e['textureKind']=='normal':
   dp=z['mapped'][...,:3].astype(int)-z['plain'][...,:3].astype(int)
   record.update(actualNormalDiagnosticChangedSourcePixels=int(np.any(dp[mask]!=0,axis=1).sum()),actualSourceMapVsPlainRGBMAE=float(np.mean(abs(dp[mask]))) if nn else None)
  vis.append(record)
  print(role,record,flush=True)
 rows[role]={'actualSourceVisibleOwners':vis,'actualOriginalNativeCount':[m['actualNativeV'],m['actualNativeT']],'actualSourceCase':a['sourceCase'],'actualLoadedSourceMaterialTextures':m['activeUV'],'actualWorldHash':a['actualGBufferHashes']['world']}
checks={'raw_qualifies':all(z['actualSourceOriginalRawSchemaQualified']for z in q['roles'].values()),'visible_each_owner':all(x['actualStockSourceVisiblePixels']>=cfg()['sourceQual']['minimumOriginalNativeVisiblePixelsPerActiveOwner'] for row in rows.values()for x in row['actualSourceVisibleOwners']),'actual_map_diagnostic':all(x['actualNormalDiagnosticChangedSourcePixels']>=cfg()['sourceQual']['minimumNormalMapSourceDiagnosticChangedPixels']for row in rows.values()for x in row['actualSourceVisibleOwners']if'actualNormalDiagnosticChangedSourcePixels'in x)}
dump(D/'qualification.json',{'scope':'Actual original source-only. Stock mapped normal diagnostic not authored truth; no candidate or held geometry/frame.','sourceRawQualificationSHA256':S(D/'raw-qualification.json'),'stockSourceReceiptSHA256':S(D/'source-render/receipt.json'),'checks':checks,'qualified':all(checks.values()),'roles':rows})
print(checks,flush=True)
