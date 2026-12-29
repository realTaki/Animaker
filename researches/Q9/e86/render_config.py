from source import *
from qualify_raw import lock
lock('prereg.sha256');lock('candidate-freeze.sha256')
c=J(D/'held-config.json');q=J(D/'raw-qualification.json');a=J(D/'candidate-receipt.json')
for x in c['qualityOrder']:
 role,arm=x.split('-')
 if arm=='F32':assert S(SOURCE[role][0])==SOURCE[role][1]
 else:assert S(D/'candidates'/f'{x}.glb')==a['roles'][role][arm]['actualCandidateSHA256']
assets={x:str(SOURCE[x.split('-')[0]][0] if x.endswith('-F32') else D/'candidates'/f'{x}.glb')for x in c['qualityOrder']}
dump(D/'held-render-config.json',{'fineResolution':cfg()['fineResolution'],'cases':c['cases'],'qualityOrder':c['qualityOrder'],'assets':assets,'activeOwners':{r:v['actualActiveTextureUVRows']for r,v in q['roles'].items()}})
