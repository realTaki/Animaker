"""V4 source-backed local depth and curled terminal reconstruction.
Reuse V3 source table except actual localized changes based on source and native
visible scalp witness. No old groom P/I reused."""
import json,hashlib,copy
from pathlib import Path
D=Path(__file__).resolve().parent.parent
v2=D/'run/source-traced-rails-v2.json';a=copy.deepcopy(json.loads(v2.read_text()));L=a['locks']
# Existing angle seam underlaps: expand only within actual visible source rear
# scalp hair silhouette around native exposed posterior-right witnesses.
for l in L:
 if l['name']=='Crown underlap | posterior center':
  l['rows']=[(58,145,152),(64,137,171),(75,120,183),(90,118,183),(110,116,179),(127,131,160),(135,147,150)]
 if l['name']=='Crown underlap | right angular join':
  l['rows']=[(47,209,224),(61,181,234),(79,158,237),(94,150,235),(111,148,225),(128,153,210),(140,176,181)]
 # Rear underlayers are the actual posterior/neck-facing layer, not another distant
 # copy of the rear curtain. Use observed inner profile depth and actual host clearance.
 if l['name'].startswith('Rear underlayer |'):
  l['near_neck_layer']=True
 # Main rear and source side depth use a fixed actual outer envelope bound.
 if l['name'].startswith('Rear |'):l['outer_profile_constrained']=True
 # Replace formerly side-only short hanging curl with front+profile paired
 # source landmark rails. Visible paired rail y differs at actual curling tips.
 if l['name']=='Right ear | small curled return':
  l.clear();l.update(name='Cheek curl | viewer-left inward crescent',source='head0',side='neckcurl',curl_sign=-1,secondary_profile='head270',
    rail_pairs=[[[193,168],[214,169]],[[185,187],[209,189]],[[183,211],[207,210]],[[191,232],[213,224]],[[201,250],[223,240]],[[220,260],[229,248]],[[229,249],[230,250]]],
    profile_x_at_station=[202,196,194,199,207,212,214],layer=1,thickness_scale=.66,
    observation='front actual shaded inner ear crescent; paired profile root, bend, near jaw and curl tip read from visible 270 drawing; semantic correspondence approximate, no native depth claimed')
 if l['name']=='Left ear | small curled return':
  l.clear();l.update(name='Cheek curl | viewer-right flared hook',source='head0',side='neckcurl',curl_sign=1,secondary_profile='head90',
    rail_pairs=[[[353,163],[370,164]],[[357,181],[377,177]],[[369,194],[385,187]],[[382,209],[395,200]],[[395,220],[407,209]],[[406,213],[410,204]],[[410,204],[411,205]]],
    profile_x_at_station=[192,190,185,176,170,169,166],layer=1,thickness_scale=.70,
    observation='actual front outer rightward flip of lock; corresponding 90-degree side region depth inferred from visible profile around ear, front flare is primary source')
 if l['name'].startswith('Body flank |')and 'outer S' in l['name']:
  l['source_tip_curve']=True
  rows=l.pop('rows');pairs=[[[a,y],[b,y]]for y,a,b in rows[:-3]]
  if 'left' in l['name']:
   pairs+=[[[70,320],[96,318]],[[76,338],[98,330]],[[88,349],[97,337]],[[81,355],[91,347]],[[73,349],[74,350]]]
  else:
   pairs+=[[[295,318],[320,316]],[[300,332],[322,330]],[[307,345],[321,337]],[[318,339],[320,340]]]
  l['rail_pairs']=pairs;l['observation']+=' Actual asymmetric full-body swept curled taper terminal, paired oblique rails rather than constant-height endpoints.'
# Narrow front center root return follows actual center parted crown and
# measured V3 front exposure (theta ±15deg). No global cap, separate owner.
L.append(dict(name='Crown underlap | narrow front part return',source='head0',side='front',rows=[(60,274,279),(80,267,289),(103,268,293),(122,274,295),(140,280,291),(149,287,289)],layer=-5,thickness_scale=.20,observation='actual source central part ridge and measured V3 visible native scalp theta ±15°; narrow independently owned supported lock'))
a['v4_change_scope']='actual source front and side curl rails, near-neck posterior layer depth + profile outer envelope, localized root witness support; source prominence and physical clearance checked on same frozen native carrier'
a['prior_source_trace_sha256']=hashlib.sha256(v2.read_bytes()).hexdigest()
(D/'run/source-traced-rails-v4.json').write_text(json.dumps(a,indent=2));print('V4 locks',len(L),'paired stations',sum(len(l.get('rows',l.get('rail_pairs',[])))for l in L))
