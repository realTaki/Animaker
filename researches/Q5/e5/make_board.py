"""Actual final sheets, identical nominal-grid masks and frozen primary scores."""
from pathlib import Path
import json,hashlib,argparse
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from scipy.ndimage import binary_erosion
from masks import cells
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--out',type=Path,required=True);a=p.parse_args();R=a.root;repo=a.repo
cfg=json.loads((R/'prompts.json').read_text());acq=json.loads((R/'acquisition-seal.json').read_text());m=json.loads((R/'mask-diagnostics.json').read_text());res=json.loads((R/'result.json').read_text());A={z['role']:z for z in cfg['anchors']};Rows={(z['role'],z['arm']):z for z in acq['rows']};M={(z['role'],z['arm']):z for z in m['rows']};Rscore={(z['role'],z['arm']):z for z in res['matched_rows']}; T={(z['role'],z['arm']):z['nominal_components']['PUPIL']['foreground_pixels_top10pct_of_payload'] for z in json.loads((R/'title-leakage-diagnostic.json').read_text())['rows']}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
W,H=2320,1570;im=Image.new('RGB',(W,H),'#f6f5f0');d=ImageDraw.Draw(im);regular='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf';F=lambda n,b=False:ImageFont.truetype(bold if b else regular,n)
def txt(x,y,s,n=21,b=False,c='#282c30'):d.text((x,y),s,font=F(n,b),fill=c)
def overlay(rgb):
 z={t['name']:q for t,q in cells(rgb)};U=np.full((256,256,3),[24,28,33],np.uint8);cols={'SCLERA':[180,190,202],'IRIS':[75,160,241],'PUPIL':[244,70,143],'HIGHLIGHTS':[255,204,52]}
 for k,c in cols.items():
  mask=z[k];edge=mask&~binary_erosion(mask);U[mask]=(U[mask]*.65+np.array(c)*.35).astype(np.uint8);U[edge]=c
 return Image.fromarray(U).resize((224,224),Image.Resampling.NEAREST)
txt(23,16,'Q5/e5 | Single-shot reference sheet vs staged preparation',39,True);txt(25,67,'Actual first-party generated assets: 2 identities, 8 calls total. Same visible source anchor; the hidden eye and side guide are NOT measured truth.',23)
txt(25,100,f"Primary exploratory gate: {res['verdict'].upper()}  |   Same-grid layer masks are direct-use proxies, with NO per-layer registration repair.",24,True,'#922f31' if res['verdict']!='pass' else '#315d40')
for i,role in enumerate(['willow','manju']):
 y=145+i*710;source=repo/A[role]['repo_path'];assert sha(source)==A[role]['sha256'];src=Image.open(source).convert('RGB');src.thumbnail((275,545),Image.Resampling.LANCZOS);im.paste(src,(20+(275-src.width)//2,y+46));txt(20,y,role.upper()+' source',25,True)
 for j,arm in enumerate(['A','B3']):
  x=315+j*997;row=Rows[role,arm];p=R/row['raw'];assert sha(p)==row['raw_sha256'];z=Image.open(p).convert('RGB');q=Rscore[(role,arm)];t=acq['budget'][role]['A_generation_seconds'if arm=='A'else'B_generation_seconds'];txt(x,y,('A · one-shot (1 call)'if arm=='A' else 'B · staged (3 calls)')+f'  |  {t:.1f}s',25,True);txt(x,y+30,f"Visible: {q['consistent']}/12 consistent · {q['contradiction']} contradictions · {q['unknown']} unknown",23)
  zz=z.resize((732,549),Image.Resampling.LANCZOS);im.paste(zz,(x,y+66));u=x+746;txt(u,y+70,'Raw nominal masks',20,True);im.paste(overlay(np.asarray(z)),(u,y+100));n=M[role,arm];v=n['mask_proxy_containment'];txt(u,y+341,'Sclera | iris | pupil | glint',16,False);txt(u,y+372,f"Pupil in iris: {v['PUPIL_inside_IRIS']['fraction_inside']:.1%}",19,True,'#a52e2e'if not n['numeric_proxy_gates']['PUPIL_inside_IRIS']else '#22633c');txt(u,y+400,f"Glint in iris: {v['HIGHLIGHTS_inside_IRIS']['fraction_inside']:.1%}",18);txt(u,y+427,f"Iris in sclera: {v['IRIS_inside_SCLERA']['fraction_inside']:.1%}",18);txt(u,y+458,'Target pupil/glint 90%',16);txt(u,y+481,'Iris 85%; proxy only',16);txt(u,y+504,'Header ink retained' if T[role,arm]>0 else 'No pupil header ink',16,False,'#a52e2e' if T[role,arm]>0 else '#315d40')
 d.line((20,y+690,W-20,y+690),fill='#c3c3b9',width=2)
im.save(a.out,quality=91,optimize=True);print(a.out,sha(a.out))
