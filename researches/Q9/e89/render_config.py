from source import *
from basis import lock
lock('prereg.sha256');lock('candidate-freeze.sha256')
c=J(D/'held-config.json');assets={};maps={}
for role in cfg()['roles']:
 key=f'{role}-source';assets[key]=str(s61.paths(role)['native']);maps[key]=None
 for arm in ('A','B'):
  key=f'{role}-{arm}';assets[key]=str(D/'candidates'/f'{key}.glb');maps[key]=J(D/'candidates'/f'{key}-map.json')
dump(D/'held-render-config.json',{'fineResolution':c['fineResolution'],'cases':c['cases'],'camera':c['camera'],'assets':assets,'controlMaps':maps})
