from source import *
import time
def lock(n):
 for l in (D/n).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
if __name__=='__main__':
 lock('qualification-lock.sha256');lock('source-dependencies.sha256')
 t=time.perf_counter();out={}
 for role,(p,h,n)in SOURCE.items():
  d,bb,rows,raw,order=inspect(role,p.read_bytes());out[role]={'actualSourceSHA256':h,'actualOriginalByteSize':p.stat().st_size,'actualNativeSourceNodeCount':len(d['nodes']),'actualActiveTextureUVRows':rows,'actualSelectedOriginalUVStreams':len(rows),'actualUnchangedInactiveUVStreams':sum(k.startswith('TEXCOORD_')for m in d['meshes']for p in m['primitives']for k in p['attributes'])-len(rows),'actualActiveTextureUVRawByteCount':sum(x['actualOriginalUVBytes']for x in rows),'actualLogicalU16Bytes':sum(x['actualLogicalU16Bytes']for x in rows),'actualLogicalU8Bytes':sum(x['actualLogicalU8Bytes']for x in rows),'actualSourceOriginalRawSchemaQualified':True}
  print(role,len(rows),[(r['nodeName'],r['textureKind'],r['originalImageWidthHeight'],r['actualOriginalSignedUVAreaCounts'])for r in rows],flush=True)
 d,_=unpack(WILLOW.read_bytes());assert not d.get('textures')and not d.get('images')
 dump(D/'raw-qualification.json',{'scope':'Actual source original active texture UV raw qualification only; no normalized integer candidate, held or image rewrite.','roles':out,'actualExcludedWillowSHA256':S(WILLOW),'actualExcludedWillowTextureCount':0,'actualRawSourceQualificationWallSeconds':time.perf_counter()-t})
 c=cfg();c0={'fineResolution':c['fineResolution'],'cases':[dict(x)for x in c['sourceDevelopment']],'qualityOrder':[role+'-F32'for role in SOURCE],'assets':{role+'-F32':str(v[0])for role,v in SOURCE.items()},'activeOwners':{role:z['actualActiveTextureUVRows']for role,z in out.items()}}
 dump(D/'source-render-config.json',c0)
