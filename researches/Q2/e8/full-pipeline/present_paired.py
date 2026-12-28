"""Assemble actual paired official source/projection images and independently check sparse errors."""
from pathlib import Path
import argparse,json,hashlib,ast
import numpy as np
from PIL import Image,ImageDraw,ImageFont
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source_points(p):
    for x in ast.parse(p.read_text()).body:
        if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id=='INPUTS' for y in x.targets):
            return {r['role']:r for r in ast.literal_eval(x.value)}
    raise ValueError('Actual frozen source not found')
def main():
    p=argparse.ArgumentParser();p.add_argument('--cpu',type=Path,required=True);p.add_argument('--gpu',type=Path,required=True);p.add_argument('--frozen-runner',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();o=a.out;o.mkdir(exist_ok=True,parents=True)
    src=source_points(a.frozen_runner)
    receipts={arm:json.loads((d/'receipt.json').read_text()) for arm,d in [('cpu',a.cpu),('gpu',a.gpu)]}
    assert receipts['cpu']['status']==receipts['gpu']['status']=='completed'
    assert receipts['cpu']['versions']==receipts['gpu']['versions']
    data={'scope':'Actual official CPU vs CUDA fitter. Both predictors and renderer CPU; both original default renderer invocations failed. Overlay is projected sparse landmark correspondence, not geometry rendering.','manualFeatureRole':'manual source mark to barycentric projected official sparse landmark','inputEquality':{},'originalReceiptSHA256':{k:sha(d/'receipt.json') for k,d in [('cpu',a.cpu),('gpu',a.gpu)]},'rows':[],'originalImageHashes':{}}
    W,H=360,370
    board=Image.new('RGB',(3*W,3*H+83),(245,247,249));draw=ImageDraw.Draw(board)
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    title=ImageFont.truetype(bold,22);lab=ImageFont.truetype(bold,15);small=ImageFont.truetype(font,14)
    draw.text((15,11),'Official GNM | same three source crops, CPU vs CUDA fitting',font=title,fill='#202b35')
    draw.text((15,43),'Cyan: manual source  |  Orange: GMR/PnP initial  |  Red: final 2,000-step projection',font=small,fill='#263744')
    draw.text((15,63),'Original renderer failed in both runs. These are actual projected points, not rendered meshes.',font=small,fill='#844a2d')
    for i,role in enumerate(('pilot','manju','willow')):
        x=i*W; files={k:d/(role+'-input.png') for k,d in [('cpu',a.cpu),('gpu',a.gpu)]}
        im={k:Image.open(f).convert('RGB') for k,f in files.items()}
        b={k:hashlib.sha256(np.asarray(v).tobytes()).hexdigest() for k,v in im.items()}
        assert b['cpu']==b['gpu']==src[role]['cloudCropRGBSHA256']
        data['inputEquality'][role]=b['cpu']
        tile=im['cpu'].resize((332,332),Image.Resampling.LANCZOS)
        board.paste(tile,(x+14,110));draw.text((x+14,86),role.capitalize()+' | actual registered crop',font=lab,fill='#263744')
        for j,(arm,d) in enumerate([('cpu',a.cpu),('gpu',a.gpu)],1):
            c=next(z for z in receipts[arm]['cases'] if z['role']==role);assert c['cropRGBSHA256']==b[arm]
            points=np.array(list(src[role]['points'].values()))
            errors=[]
            for fit in ('initialGmrPnp','final'):
                px=np.array(c[fit]['sparseProjected']);e=np.linalg.norm(px-points,axis=1);assert abs(float(e.mean())-c[fit]['manualSparseMeanPx'])<1e-8
                errors.append(float(e.mean()))
            data['rows'].append({'role':role,'arm':arm,'initialManualPx':errors[0],'finalManualPx':errors[1],'initialDetectorPx':c['initialGmrPnp']['glrMeanPx'],'finalDetectorPx':c['final']['glrMeanPx'],'fitSeconds':c['stages']['official2000StepFit'],'renderError':c.get('renderError')})
            f=d/(role+'-landmarks.png');pic=Image.open(f).convert('RGB');board.paste(pic.resize((332,332),Image.Resampling.LANCZOS),(x+14,110+j*H))
            draw.text((x+14,86+j*H),f'{arm.upper()} | manual {errors[0]:.1f} to {errors[1]:.1f}px; fit {c["stages"]["official2000StepFit"]:.1f}s',font=small,fill='#263744')
            data['originalImageHashes'][arm+'/'+f.name]=sha(f);data['originalImageHashes'][arm+'/'+files[arm].name]=sha(files[arm])
    out=o/'actual-projection-comparison.jpg';board.save(out,quality=91,subsampling=0)
    data['comparisonSHA256']=sha(out)
    (o/'projection-comparison-receipt.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':main()
