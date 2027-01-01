from pathlib import Path
import json
R=Path(__file__).resolve().parent;r=json.loads((R/'evaluation.json').read_text());p=json.loads((R/'physical.json').read_text())
print('Actual numerical gates',r['gates'])
print('Train anatomical RMS',r['anatomicalRegionMacroRMS'])
print('New held jaw/chin RMS',r['newHeldJawChinMacroRMS']['baseline'],r['newHeldJawChinMacroRMS']['refined'])
print('New held depth P95',r['newHeldCommonDepthP95MacroMM'])
for s in p['rows']:print('Actual state',s['state'],'strict',s['skinSelfStrict'],s['skinXopticsStrict'],s['skinXoralStrict'])
print('Existing board board.jpg')
