from owner_source import *
cfg=json.load(open(D/'config.json'));p=json.load(open(D/'private-owner-input.json'))
a={'A':str(SRC),'B':str(D/'candidate.glb')};r={str(i):p['shells'][n]['exteriorRawIDs']for i,n in [(248,NAMES[0]),(285,NAMES[1])]}
c=[{**x,'target':cfg['fixedWorldTarget'],'span':cfg['fixedSpanM']}for x in cfg['heldStates']]
(D/'render-config.json').write_text(json.dumps({'assets':a,'cases':c,'fineResolution':cfg['fineResolution'],'protectedNativeRows':r},indent=2)+'\n')
