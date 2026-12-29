from source import *
cfg=json.load(open(D/'config.json'))
a={'Original':str(SRC),**{x:str(D/'candidates'/f'{x}.glb')for x in ('A','B')}}
c=[{**x,'target':cfg['fixedWorldTarget'],'span':cfg['fixedSpanM']}for x in cfg['heldStates']]
(D/'render-config.json').write_text(json.dumps({'assets':a,'cases':c,'fineResolution':cfg['fineResolution']},indent=2)+'\n')
