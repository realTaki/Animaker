"""English analytical panels from recorded actual render comparisons.

The underlying image cells (real source screenshots, actual candidate
overlay pixels) are retained; labels are redrawn from the archived metrics.
The input boards are externally retained authorized study images, not source meshes.
"""
from pathlib import Path
import argparse
from PIL import Image,ImageDraw,ImageFont

BG='#182633'; WHITE='#f7fbfa'; PALE='#b9e5ef'
def font(n,bold=False):return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',n)
def put(d,x,y,lines):
    for i,line in enumerate(lines):d.text((x,y+i*24),line,font=font(15,i==0),fill=WHITE if i==0 else PALE)
def one(old,out):
    src=Image.open(old/'Private-Dense-Semantic-Curve-Study.jpg').convert('RGB')
    left=380;W=244;H=166;header=112;foot=84
    im=Image.new('RGB',(left+W*4,header+H*7+foot),BG);d=ImageDraw.Draw(im)
    d.text((12,8),'Actual eye-region surface fit: semantic seams constrain depth',font=font(24,True),fill=WHITE)
    d.text((12,40),'Real source visible surface; cyan candidate geometry, orange source region missed. Gray context evaluates occlusion.',font=font(14),fill=PALE)
    d.text((12,63),'Same 205 vertices / 321 triangles and 11 held cameras. Four shown, not a complete-head fit.',font=font(14),fill=PALE)
    for j,l in enumerate(['+22.5° / 0°','+67.5° / 0°','+112.5° / 0°','+22.5° / −15°']):
        d.text((left+j*W+6,header-19),l,font=font(14),fill=WHITE)
    rows=[
      ['Actual source','Cyan: observed Face_Eye boundary','Normal matte render'],
      ['Flat depth prior','Coverage 38.8% · region IoU 0.371','Visible depth error 21.94 mm','Source-visible to candidate 14.15 mm'],
      ['Dense sequential RGB flow','88 frontal tracks / 68 endpoints','Coverage 38.6% · region IoU 0.339','Visible depth error 14.71 mm','Source-visible to candidate 12.11 mm'],
      ['Visible 2D outer seam · 12 global','Coverage 59.2% · region IoU 0.545','Visible depth error 8.20 mm','Source-visible to candidate 4.80 mm'],
      ['Outer seam · 12 regional','Coverage 51.9% · region IoU 0.516','Visible depth error 19.31 mm','Source-visible to candidate 8.12 mm'],
      ['Outer seam + inner eye curves','Coverage 52.2% · region IoU 0.497','Visible depth error 9.44 mm','Source-visible to candidate 5.06 mm'],
      ['Oracle 2D correspondences','True identity, not inferred','Coverage 66.7% · region IoU 0.651','Visible depth error 1.26 mm','Source-visible to candidate 1.29 mm'],
    ]
    for i,l in enumerate(rows):
        y=header+i*H
        im.paste(src.crop((350,130+i*H,1326,130+(i+1)*H)),(left,y))
        put(d,12,y+12,l)
    y=header+H*7+8
    d.text((12,y),'Adjacent-view optical flow: 5 direct vs 68 chained endpoints; true tracking error 92.58→4.97 px. Coverage remains limited.',font=font(14),fill=PALE)
    d.text((12,y+24),'The seam label and correspondence oracle are known-source observations, not automatic segmentation of design art.',font=font(14),fill=PALE)
    im.save(out/'e1-actual-semantics.jpg',quality=90)
def two(old,out):
    src=Image.open(old/'Private-Two-Optical-Layers-Study.jpg').convert('RGB');left=360;W=1207;H=158;header=100
    im=Image.new('RGB',(left+W,header+H*4+80),BG);d=ImageDraw.Draw(im)
    d.text((12,8),'Two actual optical layers need different parameterized surfaces',font=font(24,True),fill=WHITE)
    d.text((12,40),'Cyan: planar eye ornament; yellow: thin eyelid crease; red: missed actual source. Same 5 training and 11 held views.',font=font(15),fill=PALE)
    for j,l in enumerate(['+22.5° / 0°','−22.5° / 0°','+67.5° / 0°','+22.5° / −15°']):
        d.text((left+j*302+4,header-20),l,font=font(14),fill=WHITE)
    rows=[
      ['Actual source','Observed source category masks','Normal matte render, enlarged'],
      ['Planar ornament + curved crease','Ornament coverage 96.52% / 0.0297 mm','Crease coverage 88.75% / 0.237 mm','Crease nearest surface 0.098 mm','Strict crossings: 0'],
      ['Planar crease control','Ornament unchanged; crease plane','Crease coverage 64.96% / 0.502 mm','Nearest surface 0.362 mm','New host crossings: 4 / 5'],
      ['Isolated actual-part replay','Ornament coverage 96.10% / 0.0493 mm','Curved crease 89.22% / 0.264 mm','Nearest surface 0.0908 mm','Strict crossings: 0'],
    ]
    for i,l in enumerate(rows):
        y=header+i*H;ys=133+i*158
        im.paste(src.crop((343,ys,1550,ys+142)),(left,y))
        put(d,12,y+5,l)
    d.text((12,header+H*4+6),'A physical primitive can be selected per observed layer; isolated masks and semantic IDs are oracle-assisted.',font=font(15),fill=PALE)
    d.text((12,header+H*4+29),'Sampled strict contact tests are not animated assembly or a whole-face likeness test.',font=font(15),fill=PALE)
    im.save(out/'e2-actual-optical-layers.jpg',quality=90)
def three(old,out):
    src=Image.open(old/'Private-Iris-Observability-Study.jpg').convert('RGB')
    left=354;W=1000;header=88;H=174
    im=Image.new('RGB',(left+W,header+H*5+76),BG);d=ImageDraw.Draw(im)
    d.text((12,7),'Actual iris: internal 2D markers improve depth but not the unseen rear edge',font=font(23,True),fill=WHITE)
    d.text((12,40),'Green = shared visible depth error ≤0.3 mm; warmer = larger error. Orange = missed source; purple = excess candidate.',font=font(14),fill=PALE)
    rows=[
      ['Actual source training markers','Known visible oracle pixel identity','Same 5 training cameras'],
      ['Actual held source masks','Two 60-triangle source iris bases','413 actual rear-visible pixels'],
      ['Outline-only · rejected','Coverage 59.6% · IoU 0.591','Visible depth MAE 2.515 mm','Source-visible to candidate 0.932 mm','Crossings 25 / 27'],
      ['Outline + internal markers · rejected','Coverage 58.7% · IoU 0.583','Visible depth MAE 0.756 mm','Source-visible to candidate 0.448 mm','Crossings 0 / 0; rear edge absent'],
      ['Front depth oracle · upper bound','Coverage 58.2% · IoU 0.569','Visible depth MAE 0.574 mm','Source-visible to candidate 0.362 mm','Crossings 39 / 32'],
    ]
    bboxes=[(350,145,1375,265),(350,294,1375,440),(350,447,1375,607),(350,611,1375,771),(350,776,1375,936)]
    for i,(lines,box) in enumerate(zip(rows,bboxes)):
        y=header+i*H; crop=src.crop(box)
        labels=[['0° · 9 marks','−45° · 7','+45° · 7','−90° · 4','+90° · 0'],['+22.5° / 0°','−67.5° / 0°','+112.5° / 0°','−157.5° / 0°','+22.5° / −15°']]
        offset=21 if i<2 else 2
        if i<2:
            for j,label in enumerate(labels[i]):d.text((left+j*200+6,y+2),label,font=font(14),fill=WHITE)
        im.paste(crop.resize((W,min(H-offset,crop.height)),Image.Resampling.LANCZOS),(left,y+offset));put(d,12,y+5,lines)
    y=header+H*5
    d.text((12,y+7),'Internal 2D oracle markers reduce shared depth error 69.9%; the missing rear surface remains an observability failure.',font=font(14),fill=PALE)
    d.text((12,y+31),'Known surface data defines oracle marker observations, not an automatic RGB tracker. No complete eye geometry accepted.',font=font(14),fill=PALE)
    im.save(out/'e3-actual-iris-observability.jpg',quality=90)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recorded-board-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(exist_ok=True);one(a.recorded_board_dir,a.output_dir);two(a.recorded_board_dir,a.output_dir);three(a.recorded_board_dir,a.output_dir)
