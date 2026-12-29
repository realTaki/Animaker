"""One bounded source-informed correction after actual v1 visibility/contact review.
Preserve exact v1 controls. Refine source sibling-rail overlap, smaller ear returns,
side inner long curtains, and separate thin source-crown underlaps for observed
missing scalp coverage. No prior groom mesh reused.
"""
import json,hashlib
from pathlib import Path
from copy import deepcopy
D=Path(__file__).resolve().parent.parent
p=D/'run/source-traced-rails.json';a=deepcopy(json.loads(p.read_text()))
L=a['locks']
# Two torso-flank inner return locks now use actual measured side profile inner
# visible swathe; earlier separate source front traces remain lateral estimates.
profile=[[120,778,818],[149,768,803],[175,762,796],[196,763,805],[220,758,806],[247,751,800],[276,738,793],[301,747,787],[327,746,778],[351,756,784],[376,744,773],[398,743,765],[417,754,765],[424,759,762]]
for l in L:
 if l['name']=='Body flank | viewer-left inner return':
  l['secondary_front_rows']=l['rows'];l['rows']=profile;l.update(source='body270',side='longside',longside_sign=-1,observation='actual right-profile global body pixels along visible near-neck/long inner hair; front left matching lock center gives approximate lateral x; source correspondence not calibrated')
 if l['name']=='Body flank | viewer-right inner return':
  l['secondary_front_rows']=l['rows'];l['rows']=profile;l.update(source='body270',side='longside',longside_sign=1,observation='actual side profile depth and true opposite front visible lock lateral estimate; use profile depth reflected to unobserved opposite body side, an explicit symmetry prior')
 if l['name']=='Left ear | small curled return':
  l['rows']=[(167,155,181),(193,145,174),(217,137,165),(240,139,168),(255,137,158),(264,145,149)]
 if l['name']=='Right ear | small curled return':
  l['rows']=[(166,185,211),(189,168,195),(213,170,202),(236,183,216),(254,188,207),(268,198,202)]
 # Tighten actual terminal cross section; use round tapered tip, not folded broad wedge.
 if l['name']=='Rear | left inner S-lock':l['rows'][-2:]=[(379,104,123),(387,114,116)]
 if l['name']=='Fringe | right outer crescent':l['rows'][-2:]=[(203,360,373),(217,360,362)]
# Source-visible crown gaps evidenced by actual v1 red ownership map. These thin
# individual root returns follow the actual observed source parting boundaries;
# separate owners, no one-piece scalp shell. All lower ends taper under visible locks.
def add(name,source,side,rows,layer=-4,thick=.25):
 L.append(dict(name=name,source=source,side=side,rows=rows,layer=layer,thickness_scale=thick,observation='small source-traced crown seam return hiding actual visible v1 upper scalp; deliberately inferred depth from native scalp rays; independent thin root owner, no giant cap'))
add('Crown underlap | left front seam','head0','front',[(60,265,272),(78,247,268),(97,231,266),(115,220,259),(130,222,247),(141,234,237)])
add('Crown underlap | right front seam','head0','front',[(61,280,288),(79,280,309),(96,285,327),(116,300,344),(131,317,347),(146,338,341)])
add('Crown underlap | posterior center','body180','rear',[(58,146,151),(72,128,165),(90,122,176),(110,118,176),(125,128,159),(134,145,148)],-4,.22)
add('Crown underlap | left angular join','head90','side',[(52,172,183),(71,154,204),(90,156,217),(111,169,224),(130,188,229),(139,208,212)],-4,.23)
add('Crown underlap | right angular join','head270','side',[(48,213,222),(68,191,237),(89,176,236),(109,161,225),(129,153,211),(138,177,181)],-4,.23)
a['v2_change_scope']='One second-pass correction to actual v1 scalp/neck gaps, too-uniform pigment, root overlap ordering; source point table retained separately. Crossings physical and not silently count as closed fit.'
a['prior_source_trace_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
(D/'run/source-traced-rails-v2.json').write_text(json.dumps(a,indent=2));print('locks',len(L),'rows',sum(len(l.get('rows',l.get('rail_pairs',[])))for l in L))
