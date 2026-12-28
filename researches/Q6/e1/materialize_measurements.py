import json,hashlib,time
from pathlib import Path
from PIL import Image
p=Path(__file__).resolve().parent
def sha(q):return hashlib.sha256(Path(q).read_bytes()).hexdigest()
rows=json.loads((p/'measure/measure-roster.json').read_text())
keys='C S J N W R K H E EH1 EH2 EW1 EW2 L Rw HC1 HC2 HB1 HB2 G U O1 O2 SW1 SW2'.split()
axis_pairs={'height':('C','S'),'head':('C','J'),'overall_width':('L','Rw'),'crown_to_neck':('C','N'),'crown_to_waist':('C','W'),'crown_to_wrist':('C','R'),'crown_to_knee':('C','K'),'torso':('N','W'),'waist_to_sole':('W','S'),'eye_height':('EH1','EH2'),'eye_width':('EW1','EW2'),'eye_to_chin':('E','J'),'hair_height':('C','H'),'hair_cap_width':('HC1','HC2'),'hair_lower_width':('HB1','HB2'),'lower_garment_length':('W','G'),'upper_garment_length':('U','W'),'outer_garment_length':('O1','O2'),'near_sleeve_width':('SW1','SW2')}
marks={}
for q in ['marks-manju.tsv','marks-willow.tsv','marks-controls.tsv']:
    for line in (p/q).read_text().splitlines():
        if not line or line.startswith('#'):continue
        id,sector,*data=line.split();assert len(data)==len(keys) and id not in marks
        marks[id]=(sector,dict(zip(keys,[None if k=='-' else tuple(map(float,k.split(','))) for k in data])))
assert len(marks)==len(rows)==32
groups={}
for r in rows:
    assert sha(r['path'])==r['sha256']
    sector,m=marks[r['id']]
    def to_img(pt):return [round(pt[0]*r['x_scale'],4),round(pt[1]*r['y_scale'],4)]
    obs={k:None if m[a] is None or m[b] is None else [to_img(m[a]),to_img(m[b])] for k,(a,b) in axis_pairs.items()}
    # Bounds are verified, no clipping or guess. Missing endpoints remain missing.
    assert all(0<=xy[0]<r['width'] and 0<=xy[1]<r['height'] for ls in obs.values() if ls for xy in ls),(r['id'],r['width'],r['height'],obs)
    v={'id':r['id'],'sector':sector,'upright':True,'full_body':True,'width':r['width'],'height':r['height'],'source_rgb_sha256':r['sha256'],'observations':obs,'missing_reasons':{k:'hidden or visually ambiguous in actual RGB; no inferred hidden point'for k,x in obs.items()if x is None}}
    g=groups.setdefault(r['role'],dict(id=r['role'],kind=r['kind'],anchors={},queries=[]))
    if r['anchor']:g['anchors'].setdefault(r['arm'],[]).append(v)
    else:g['queries'].append(v)
o={'schema':1,'scope':'author visible RGB manual approximations, not automated pixel extraction, no QA labels or raw HJT truth in scorer','pane_roster_sha256':sha(p/'measure/measure-roster.json'),'marks_sha256':{q:sha(p/q)for q in ['marks-manju.tsv','marks-willow.tsv','marks-controls.tsv']},'datasets':list(groups.values())}
q=p/'measurements.json';q.write_text(json.dumps(o,indent=2,allow_nan=False));print('measurements',sha(q),len(rows))
