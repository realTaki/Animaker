"""Make an approximate source-above / actual exported-model-below board.
The primary author-supplied film is distinct from the inferred four-view
design. Decode only observed frames. No per-view deformation or 3D scan
claim; the reference crop uses a manually observed crown-chin scale.
"""
from pathlib import Path
import sys,json,hashlib,subprocess,io
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[2]
movie,render,out=map(Path,sys.argv[1:4])
label=sys.argv[4] if len(sys.argv)>4 else 'MODEL'
data=json.loads((root/'scratch/willow/profile/hair-film-observed.json').read_text())
assert hashlib.sha256(movie.read_bytes()).hexdigest()==data['sourceSHA256']
W,H=380,475;head=124;anchor=(190,48)
font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',n)
board=Image.new('RGB',(4*W+30,2*H+132),'#f2ece2');draw=ImageDraw.Draw(board)
draw.text((20,17),'WILLOW  /  OBSERVED FILM vs '+label+' 3D',fill='#41382f',font=font(29))
draw.text((20,56),'Raw source above • independent imported model below • same approximate crown/head scale, no fitted camera',fill='#6f6358',font=font(17))
m=data['actualCamera']
def project(im,crown,source_head,background):
    k=source_head/head;aff=(k,0,crown[0]-anchor[0]*k,0,k,crown[1]-anchor[1]*k)
    a=im.convert('RGBA').transform((W,H),Image.Transform.AFFINE,aff,resample=Image.Resampling.BICUBIC)
    temp=Image.new('RGB',(W,H),background);temp.paste(a,(0,0),a);return temp
facts=[]
for i,v in enumerate(data['views']):
    raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(v['time']),'-i',str(movie),'-frames:v','1','-vf','scale=644:804','-f','image2pipe','-vcodec','png','-threads','1','-'])
    src=Image.open(io.BytesIO(raw));assert src.size==tuple(data['referenceSize'])
    actual=Image.open(render/v['reviewFile']);assert actual.size==tuple(m['fullCanvas'])
    source_head=v['chinY']-v['crown'][1] if v['chinY'] is not None else v['approxHeadPx']
    a=project(src,v['crown'],source_head,'#e5ddcf');b=project(actual,m['crown'],m['crownChinPx'],'#e5ddcf')
    x=7+i*(W+4);draw.text((x+7,88),v['label'],fill='#554b3e',font=font(21));board.paste(a,(x,118));board.paste(b,(x,118+H+4))
    if v['chinY'] is not None:
        facts.append({'time':v['time'],'projectedHeadPx':source_head,'cowlickHeightInHead':(v['crown'][1]-v['cowlickTopY'])/source_head,'visibleTipLengthInHead':(v['visibleTipY']-v['crown'][1])/source_head if 'visibleTipY' in v else None,'sourceWidthsInHead':[[ (y-v['crown'][1])/source_head,(r-l)/source_head] for y,l,r in v.get('visibleWidths',[]) ]})
board.save(out,quality=95)
print(json.dumps(facts,indent=2))
