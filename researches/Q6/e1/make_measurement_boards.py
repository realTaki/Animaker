import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
priv=json.loads((p/'private-panel-map.json').read_text())
controls=json.loads((p/'controls/receipt.json').read_text())
d=p/'measure';d.mkdir(exist_ok=True)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',10)
med=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
groups=[];meta=[]
for row in priv:
    groups.append((row['role']+'-'+row['arm'],[dict(id=x['id'],path=str(p/'blind'/row['role']/x['file']),role=row['role'],arm=row['opaque_label'],anchor=x['anchor'],kind=row['kind'],index=i) for i,x in enumerate(row['panels'])]))
for mod in controls['models']:
    groups.append((mod['model'],[dict(id=mod['model']+'-'+str(i),path=str(p/'controls'/mod['model']/x['file']),role=mod['model'],arm='same',anchor=x['anchor'],kind='known_same',index=i) for i,x in enumerate(mod['camera_roster'])]))
for name,ls in groups:
    bodies=Image.new('RGB',(3*338,2*510),(27,29,33));head=Image.new('RGB',(3*338,2*320),(27,29,33));db=ImageDraw.Draw(bodies);dh=ImageDraw.Draw(head)
    for i,r in enumerate(ls):
        im=Image.open(r['path']).convert('RGB');W,H=im.size;dh0=440;dw=round(W*dh0/H);a=im.resize((dw,dh0),Image.Resampling.LANCZOS)
        # display grid uses exact known affine to original. Head inset at 2x displayed scale.
        a=a.convert('RGBA');grid=Image.new('RGBA',a.size);g=ImageDraw.Draw(grid)
        for x in range(0,dw,20):g.line((x,0,x,dh0), fill=(0,105,125,70));g.text((x+1,1),str(x),font=small,fill=(30,50,55,220))
        for y in range(0,dh0,20):g.line((0,y,dw,y),fill=(145,56,85,85));g.text((1,y+1),str(y),font=small,fill=(90,30,40,230))
        a=Image.alpha_composite(a,grid).convert('RGB')
        xi=(i%3)*338;yi=(i//3)*510;db.text((xi+3,yi+2),f'{i} | {r["id"]} | panel {W}x{H}',font=med,fill='white');bodies.paste(a,(xi+8,yi+26))
        # zoom top 29% in original, central subject if wide; actual head position
        # may be off-center, crop only y; use full panel width then fit horizontally;
        # 1.5x body display for typical panel; every 10 display coordinate units.
        y1=140;scale=min(2.0,325/dw);hw=round(dw*scale);hh=round(y1*scale)
        zoom=im.crop((0,0,W,round(H*y1/dh0))).resize((hw,hh),Image.Resampling.LANCZOS).convert('RGBA')
        grid2=Image.new('RGBA',zoom.size);h2=ImageDraw.Draw(grid2)
        for x in range(0,dw,10):h2.line((round(x*scale),0,round(x*scale),hh),fill=(0,105,125,65));h2.text((round(x*scale)+1,1),str(x),font=small,fill=(30,50,55,255))
        for y in range(0,y1,10):h2.line((0,round(y*scale),hw,round(y*scale)),fill=(145,56,85,65));h2.text((1,round(y*scale)+1),str(y),font=small,fill=(90,30,40,255))
        zoom=Image.alpha_composite(zoom,grid2).convert('RGB')
        yj=(i//3)*320;dh.text((xi+3,yj+2),f'{i} | {r["id"]} | same panel coords',font=font,fill='white');head.paste(zoom,(xi+6,yj+24))
        meta.append(dict(**r,sha256=sha(r['path']),width=W,height=H,display_width=dw,display_height=dh0,x_scale=W/dw,y_scale=H/dh0))
    bodies.save(d/(name+'-body.jpg'),quality=93);head.save(d/(name+'-head.jpg'),quality=93)
(d/'measure-roster.json').write_text(json.dumps(meta,indent=2));print('actual measurement panels',len(meta),'receipt',sha(d/'measure-roster.json'))
