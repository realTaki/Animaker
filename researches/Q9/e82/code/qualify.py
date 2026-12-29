"""Read only actual known original native source payload metadata and actual source authored clips. No candidate bank or held geometry/render."""
from source import *
r={}
for k in CASES:
 s=source(k);q=metadata_summary(s)
 assert len(q['actualDuplicateGroups'])>=10 and q['actualSourceKnownDataSavingsFraction']>=.05 and all(v['actualAliasNonzeroKeyNames']for v in q['actualNativeOriginalClips'].values())
 assert all(len(v['names'])>=2 for v in q['actualDuplicateGroups'])
 r[k]=q
 print(k,q['actualNativeChannelCount'],q['actualUniquePayloadCount'],q['actualRawSeparateFieldBytes'],q['actualUniqueFieldBytes'],q['actualPerChannelFullWeightsBytes'],q['actualSourceKnownDataSavingsFraction'],[(n,v['actualAliasNonzeroKeyNames'])for n,v in q['actualNativeOriginalClips'].items()],flush=True)
out={'sourceCases':r,'sourceQualificationOnly':True,'scope':'Exact actual original decoded sparse native fields and clip metadata, native original source-only aliases already authored; no target construction, output bank, sampled held pose or images. All original dN retained opaque encoded source, no additive/shading interpretation or Unity/FBX re-export parity.'};wr(D/'source-qualification.json',out);print(hf(D/'source-qualification.json'))
