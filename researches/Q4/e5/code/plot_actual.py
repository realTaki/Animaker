import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
def main():
 R=Path(__file__).resolve().parents[1];p=json.load(open(R/'results'/'physical-result.json'));b=json.load(open(R/'results'/'bvh-result.json'));A,B=[b['arms'][k] for k in 'AB']
 im=Image.new('RGB',(1030,520),(25,30,41));d=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15);sm=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20)
 d.text((15,9),'Actual local deformation vs global geometric fidelity',font=bold,fill='white')
 d.text((15,45),'Same 4,476 triangles; source native mouth weights, not synthetic movement',font=font,fill='white')
 x0,y0,W,H=65,94,438,355
 def pos(x,y):return x0+x*W,y0+(1-y)/2*H
 for y in [-1,-.5,0,.5,1]:
  x,v=pos(0,y);d.line((x0,v,x0+W,v),fill=(115,90,98) if y==0 else (53,62,75),width=2 if y==0 else 1);d.text((x0-33,v-7),f'{y:g}',font=sm,fill='white')
 for x in [0,.25,.5,.75,1]:
  a,v=pos(x,-1);d.text((a-8,v+5),f'{x:g}',font=sm,fill='white')
 colors={'source':(196,204,213),'A':(250,119,145),'B':(85,216,244)}
 for k,col in colors.items():
  q=[pos(x['weight'],x['localNormalDotMin']) for x in p['arms'][k]['weights']];d.line(q,fill=col,width=4)
  for x,y in q:d.ellipse((x-3,y-3,x+3,y+3),fill=col)
 d.text((65,70),'Minimum actual local face normal dot',font=font,fill='white');d.text((92,482),'Native Lips_part weight (0..1)',font=font,fill='white')
 for i,k in enumerate(colors):
  x=94+i*135;d.line((x,505,x+22,505),fill=colors[k],width=4);d.text((x+26,495),k,font=sm,fill='white')
 x=555;d.text((x,70),'Actual source error (mm RMS)',font=font,fill='white')
 metrics=[('Oral displacement',A['oralDisplacementField']['rmsMm'],B['oralDisplacementField']['rmsMm']),('Posed oral shape',A['meanPosedOralNearestRMSMm'],B['meanPosedOralNearestRMSMm']),('Other semantic ring',A['meanOtherSemanticNearestRMSMm'],B['meanOtherSemanticNearestRMSMm']),('Global symmetric shape',A['meanGlobalRMSMm'],B['meanGlobalRMSMm'])]
 for i,(name,a,v) in enumerate(metrics):
  y=101+i*93;d.text((x,y),name,font=font,fill='white')
  for j,(k,bv) in enumerate([('A',a),('B',v)]):
   yy=y+26+j*23;d.rectangle((x,yy,x+bv/.45*350,yy+16),fill=colors[k]);d.text((x+bv/.45*350+6,yy-1),f'{bv:.4f}',font=sm,fill='white')
 im.save(R/'results'/'actual-motion-metric-chart.jpg',quality=94)
if __name__=='__main__':main()
