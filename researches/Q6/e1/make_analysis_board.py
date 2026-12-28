import json,math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent
def load(q):return json.loads(q.read_text())
R=load(p/'result.json')['result'];pred=load(p/'predictions-frozen.json')['rows'];labels=load(p/'blind/reviewer-qa62.json')['labels']
W,H=1540,1630
b=Image.new('RGB',(W,H),(26,29,35));d=ImageDraw.Draw(b)
font=lambda size:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)
bold=lambda size:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',size)
fg=(239,241,245);muted=(175,184,194);good=(72,187,139);bad=(232,108,100);unk=(229,181,76)
def text(x,y,s,size=22,color=fg,heavy=False):d.text((x,y),s,font=bold(size)if heavy else font(size),fill=color)
def fit(path,x,y,w,h):
 im=Image.open(path).convert('RGB');im.thumbnail((w,h),Image.Resampling.LANCZOS);b.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
def panel(root,id,x,y,w,h):fit(root/(id+'.png'),x,y,w,h)
text(24,15,'Q6/e1 | Coherent reference style vs view variation',35,fg,True)
text(24,62,'NEGATIVE 4/7 preregistered gates | 1 independent held identity, 2 genuine stochastic generations',22,unk,True)
text(24,95,'Candidate C uses four visible semantic groups; B0 head / height and B1 global landmark baseline.',19,muted)
# Side-by-side actual anchor families, real images no invented view angles.
text(24,136,'Manju actual reference anchors (not held queries)',23,fg,True)
ro=load(p/'blind/Manju/review-roster.json')
for j,g in enumerate(['X','Y']):
 xx=24+j*390;text(xx,173,f'{g} | independent visual family',20,fg,True)
 for ii,x in enumerate(ro['anchor_groups'][g]):panel(p/'blind/Manju',x['id'],xx+ii*180,203,170,300)
# aggregate bars
x0=844;text(x0,142,'Independent held labels: 4 X + 4 Y',20,fg,True)
for i,a in enumerate(['B0','B1','C']):
 y=182+i*64;z=R['held_ai']['arms'][a];text(x0,y,a,21,fg,True)
 for k in range(8):
  c=good if k<z['correct'] else bad if k<z['correct']+z['wrong'] else unk
  d.rounded_rectangle((x0+48+k*43,y,x0+85+k*43,y+30),radius=4,fill=c)
 text(x0+415,y,f'{z["correct"]} correct / {z["abstain_labelled"]} abstain',18)
text(x0,389,'C: 6 weak-margin + 1 vote failure',19,unk,True)
text(x0,426,'Pooled deviation 0.3749 → 0.3567',19,fg)
text(x0,451,'4.86% improvement; required 10%',19,unk)
text(x0,479,'No wrong accepted assignments in any arm.',17,muted)
# all 8 held panels shown in blinded roster order
text(24,530,'All 8 independently labelled generated queries | green correct • amber abstain • red wrong',22,fg,True)
rows={r['query']:r for r in pred if r['dataset']=='Manju'}
for i,rec in enumerate(ro['queries']):
 id=rec['id'];x=24+i*188;row=rows[id];lab=labels[id]
 d.rounded_rectangle((x,567,x+180,963),radius=8,outline=(83,93,105),width=2)
 text(x+5,572,id+'  QA '+lab,17,fg,True);panel(p/'blind/Manju',id,x+3,599,174,312)
 for j,a in enumerate(['B0','B1','C']):
  v=row['arms'][a]['decision'];r=good if v==lab else unk if v=='abstain' else bad;lab2='—' if v=='abstain' else v
  xx=x+4+j*57;d.rounded_rectangle((xx,916,xx+52,951),radius=4,fill=r);text(xx+5,923,a+' '+lab2,13,(18,22,24),True)
# actual natural discovery
text(24,982,'Natural Willow discovery pair (separate generated sheets; no 3D calibration)',22,fg,True)
wr=load(p/'blind/Willow/review-roster.json')
for j,g in enumerate(['X','Y']):
 x=24+j*200;text(x,1016,f'{g} anchor',17,fg,True)
 # use front anchor based on actual observed pose from measurement
 rowm=load(p/'measurements.json')['datasets'][1]
 front=next(q['id'] for q in rowm['anchors'][g]if q['sector']=='front')
 panel(p/'blind/Willow',front,x,1040,185,250)
text(440,1023,'All arms: 2/4 correct, 0 wrong, 2 rear abstentions',20,fg)
text(440,1057,'Observed style differences include head/eye shape, hair bulk and cape.',18,muted)
text(440,1090,'Same-role silhouette proportions were the strongest separable clue.',18,muted)
text(440,1123,'C nearest class was correct on all 8 held panels (diagnostic only);',18,muted)
text(440,1150,'B1 also ranked all 8 correctly. Frozen margins rejected many.',18,muted)
# ordinary true source render evidence
text(24,1304,'Actual HJT fixed-mesh RGB negatives | independent same-style across viewpoint, no AI camera assumption',22,fg,True)
for j,(model,ids)in enumerate([('Fischl',[0,1,3,4]),('Lumine',[0,1,3,4])]):
 x=24+j*750;text(x,1337,f'{model} original source geometry, matte render',18,fg,True)
 for i,f in enumerate(ids):fit(p/'controls'/model/f'v{f:02d}.png',x+i*172,1364,158,192)
text(24,1569,'Both real models combined: B0 6/8 • B1 8/8 • C 6/8 accepted same-style; 0 false alarms for each.',18,fg)
text(24,1596,'Actual RGB only, manual approximate semantic measurements. Generated views are not known 3D camera truth.',17,muted)
b.save(p/'analysis.jpg',quality=91,optimize=True)
