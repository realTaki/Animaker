"""One actual-frame, heatmap, and performance summary board. No refit."""
import argparse,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);args=p.parse_args()
d=args.study;result=json.loads((d/'result.json').read_text());rows={x['frames'][0]:x for x in result['rows']}
width=1260;pad=16;colw=245;H=220;rowh=266;top=126;bottom=330
im=Image.new('RGB',(width,top+3*rowh+bottom),(22,25,31));dr=ImageDraw.Draw(im)
title=ImageFont.load_default(size=24);body=ImageFont.load_default(size=16);small=ImageFont.load_default(size=13)
def text(x,y,s,f=body,c='white'):dr.text((x,y),s,font=f,fill=c)
text(pad,10,'Willow real reference-video temporal consistency | Q5 actual case study',title)
text(pad,44,'Gemini user-provided silent reference, 720 real frames / 24 fps; camera yaw and physical mesh are unknown.',body,(197,213,224))
text(pad,69,'105 contiguous pairs, two independent raw-frame reviewers: 104 ordinary, 1 known discovery (no held positives).',body,(197,213,224))
for j,lb in enumerate(['Actual before','Actual after','Raw RGB','Flow-warp residual','Visibility-gated residual']):text(pad+j*colw,100,lb,body)
cases=[(568,'DISCOVERY: sudden hair/cuff/coat change plus broad pose jump'),
       (655,'Ordinary sword/hilt reveal: apparent visibility changes, no confirmed side swap'),
       (179,'Ordinary eye reveal: progressive change at face silhouette')]
for r,(f,desc)in enumerate(cases):
 v=rows[f];y=top+r*rowh;file=d/'frozen-scores'/f'diagnostic-{f}-{f+1}.jpg';old=Image.open(file).convert('RGB')
 w=old.width//5
 for j in range(5):
  c=old.crop((j*w,42,(j+1)*w,322));c.thumbnail((colw-8,H),Image.Resampling.LANCZOS)
  x=pad+j*colw+(colw-c.width)//2
  im.paste(c,(x,y+(H-c.height)//2))
 cdisp='UNKNOWN' if v['C'] is None else f"{v['C']:.3f} {v['C_decision']}"
 text(pad,y+H+4,f"Frames {f}->{f+1}, {f/24:.3f}s | {desc}",body)
 text(pad,y+H+25,f"A {v['A']:.3f} {v['A_decision']}  |  B {v['B']:.3f} {v['B_decision']}  |  C {cdisp}, reciprocal coverage {v['C_min_coverage']:.1%}",small,(255,201,143) if f==568 else (197,213,224))
y=top+3*rowh+4
text(pad,y,'Known discovery detail: actual source crops (not generated edits)',body)
for j,f in enumerate([566,568,569,571]):
 src=Image.open(d/f'frame-{f}.png');cc=src.crop((512,467,583,531)).resize((142,128),Image.Resampling.NEAREST);hh=src.crop((570,0,695,80)).resize((150,96),Image.Resampling.LANCZOS)
 x=pad+j*305;text(x,y+25,f'Frame {f}',small)
 im.paste(cc,(x,y+45));im.paste(hh,(x+145,y+50))
text(pad,y+180,'Cuff mark emerges near a boundary; hair hook and lock shapes change. Actual 3D cause cannot be assigned.',body,(197,213,224))
text(pad,y+207,'Frozen thresholds from 50 head/hair ordinary pairs; 38 body ordinary confirmation pairs:',body)
text(pad,y+230,'A raw: 0/38 false alerts, discovery missed.  B flow: 7/38 false alerts, discovery rank 1 / alert.',body)
text(pad,y+254,'C visibility gate: 8/38 false alerts; discovery UNKNOWN (46.78% coverage).',body,(255,201,143))
text(pad,y+278,'PRIMARY GATE: FAIL. Gray = no reliable residual correspondence. Unknown is not ordinary/no error.',body,(255,201,143))
im.save(d/'temporal-case-study.jpg',quality=92,optimize=True)
print(im.size,(d/'temporal-case-study.jpg').stat().st_size)
