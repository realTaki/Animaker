import random,json,hashlib,time
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rng=random.Random(98461)
def opaque():return ''.join(rng.choices('ABCDEFGHJKLMNPQRSTUVWXYZ23456789',k=6))
# Genuine returned images have unequal columns due to figure widths; use a full roster,
# whitespace boundaries between adjacent figures, no clipped hands/props, no omission.
def rows(boxes,y0,y1):return [(a,y0,b,y1) for a,b in zip(boxes,boxes[1:])]
roster=[
 {'role':'Manju','kind':'held_ai','arm':'A','file':'manju-A.png','views':[0,45,90,180,-90,-45],
  'boxes':rows([0,374,710,1024],0,768)+rows([0,380,640,1024],768,1536),'anchors':[0,2]},
 {'role':'Manju','kind':'held_ai','arm':'B','file':'manju-B.png','views':[0,45,90,180,-90,-45],
  'boxes':rows([0,365,702,1024],0,768)+rows([0,365,640,1024],768,1536),'anchors':[0,2]},
 {'role':'Willow','kind':'discovery','arm':'A','file':'willow-A.jpg','views':[0,90,180,-90],
  'boxes':rows([0,790,1340,2016,2688],0,1512),'anchors':[0,1]},
 {'role':'Willow','kind':'discovery','arm':'B','file':'willow-B.jpg','views':[0,90,180,-90],
  'boxes':rows([0,735,1344,2016,2688],0,1512),'anchors':[0,1]}
]
base=ROOT/'blind';base.mkdir(exist_ok=True)
priv=[]; pub=[]
for role in sorted(set(x['role']for x in roster)):
    g=[x for x in roster if x['role']==role]
    labels=['X','Y'];rng.shuffle(labels)
    d=base/role;d.mkdir(exist_ok=True)
    info={'role':role,'anchor_groups':{k:[] for k in labels},'queries':[]}
    for row,lab in zip(g,labels):
        f=ROOT/'inputs'/row['file'];im=Image.open(f).convert('RGB')
        r={'role':role,'kind':row['kind'],'arm':row['arm'],'source':row['file'],'sha256':sha(f),'opaque_label':lab,'panels':[]}
        assert len(row['boxes'])==len(row['views'])
        for i,(box,yaw)in enumerate(zip(row['boxes'],row['views'])):
            id=opaque();p=d/(id+'.png');im.crop(box).save(p)
            w,h=Image.open(p).size
            rec=dict(id=id,file=p.name,sha256=sha(p),width=w,height=h)
            r['panels'].append(dict(**rec,box=box,requested_yaw=yaw,original_index=i,anchor=i in row['anchors']))
            if i in row['anchors']:info['anchor_groups'][lab].append(rec)
            else:info['queries'].append(rec)
        priv.append(r)
    rng.shuffle(info['queries'])
    for group in info['anchor_groups'].values():rng.shuffle(group)
    f=d/'review-roster.json';f.write_text(json.dumps(info,indent=2))
    pub.append(dict(role=role,roster_sha256=sha(f),anchors=len(sum(info['anchor_groups'].values(),[])),queries=len(info['queries'])))
    # Separate boards: arbitrary anchor groups and mixed opaque queries.
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    def board(items,filename,title,cols):
        tw,th=245,460;nr=(len(items)+cols-1)//cols
        b=Image.new('RGB',(cols*tw,48+nr*(th+30)),(33,35,41));dr=ImageDraw.Draw(b);dr.text((12,8),title,font=font,fill='white')
        for i,(label,rec) in enumerate(items):
            j,k=divmod(i,cols);x=k*tw;y=48+j*(th+30)
            a=Image.open(d/rec['file']);a.thumbnail((tw-8,th),Image.Resampling.LANCZOS)
            dr.text((x+6,y+3),label+' '+rec['id'],font=small,fill='white')
            b.paste(a,(x+(tw-a.width)//2,y+22+(th-a.height)//2))
        b.save(d/filename,quality=92)
    board([(k,p)for k in sorted(info['anchor_groups'])for p in info['anchor_groups'][k]],'anchors.jpg',role+' | Opaque reference families',4)
    board([('',p)for p in info['queries']],'queries.jpg',role+' | Independent mixed views',4)
(ROOT/'private-panel-map.json').write_text(json.dumps(priv,indent=2))
(ROOT/'blind-receipt.json').write_text(json.dumps({'method':'exact lossless panel crops, all figures; no flips or visual edits','source_files':[{'role':r['role'],'source':r['source'],'sha256':r['sha256']} for r in priv],'public_rosters':pub,'map_sha256':sha(ROOT/'private-panel-map.json'),'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2))
print('blind receipt',sha(ROOT/'blind-receipt.json'),pub)
