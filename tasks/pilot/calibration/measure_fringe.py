"""Recover Pilot's numeric fringe handles from local film frames + genuine mesh-ID
renders. No film or rendered frame is embedded; keep raw evidence private.
See docs/turnaround-fitting.md. Camera assignments here are estimates from this film.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reference.pilot.calibration.fit_static_fringe import offsets_at_capture
from base.fit.visible_handles import registered_box,read_box,tip_from_mask,edge_peaks,assign_visible
STATIONS={0:1,-19:6,-26:7,-34:8,-42:9,-52:10,-60:11,19:37,32:36,44:35,55:34}

def box(im,height):
    return registered_box(im,height,201,(113,10),(226,238))

def leaves(raw):
    r,g,_=raw.transpose(2,0,1)
    return [tip_from_mask((abs(r-round(255*i/8))<=2)&(abs(g-51)<=2)) for i in range(1,8)]

def observe(src,mask):
    r,g,b=src.transpose(2,0,1)
    peaks=edge_peaks(nd.binary_closing((r>167)&(r>g+7)&(g>b+1)),(78,155))
    def valid(x,y):
        if y>146 or x<1 or x>=src.shape[1]-1:return False
        a,c,d=src[y-11:y-2,x-1:x+2].transpose(2,0,1)
        navy=(a<106)&(c<111)&(d<145)&(d>=a+2);iris=(c>86)&(d>a+36)&(c>a+14)
        return navy.mean()>=.34 and iris.mean()<=.09
    return assign_visible(leaves(mask),peaks,valid,scale=(12,16))

def run(c,source,baseline,after=None,overlays=None):
    if overlays:overlays.mkdir(exist_ok=True,parents=True)
    measurements={};errors={}
    for th in c['fitYaw']+c['checkYaw']:
        raw=Image.open(source/f'{STATIONS[th]:03d}.png');base=Image.open(baseline/f'{th}.png');aff=box(base,391)
        src=read_box(raw,box(raw,511));m=observe(src,read_box(base,aff))
        matches=[dict(leafId=i+1,**v) for i,v in m.items() if i+1 in c['leafIds']]
        measurements[str(th)]=matches
        if after:
            tips=leaves(read_box(Image.open(after/f'{th}.png'),aff));rows=[]
            for v in matches:
                new=tips[v['leafId']-1];target=np.asarray(v['referencePx'])
                rows.append(dict(leafId=v['leafId'],missing=new is None,before=float(np.linalg.norm(v['modelPx']-target)),after=None if new is None else float(np.linalg.norm(new-target))))
            errors[str(th)]=rows
        if overlays:
            out=Image.fromarray(src.astype('uint8'));pen=ImageDraw.Draw(out)
            for v in matches:
                x,y=v['modelPx'];X,Y=v['referencePx'];pen.ellipse((x-2,y-2,x+2,y+2),outline='cyan');pen.ellipse((X-1,Y-1,X+1,Y+1),fill='yellow');pen.text((X+2,Y),str(v['leafId']),fill='orange')
            out.save(overlays/f'{th}.png')
    return dict(c,observations=measurements),errors

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source_frames',type=Path);p.add_argument('baseline_id_frames',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--role-record',type=Path,default=Path(__file__).resolve().parents[1]/'profile/pilot-fringe-turntable.json')
    p.add_argument('--baseline-profile',type=Path,required=True,help='Exact role profile used to render the baseline ID images')
    p.add_argument('--candidate-id-frames',type=Path);p.add_argument('--scores',type=Path);p.add_argument('--overlay-dir',type=Path);args=p.parse_args()
    if bool(args.candidate_id_frames)!=bool(args.scores):p.error('Supply both candidate IDs and a score path')
    c,res=run(json.loads(args.role_record.read_text()),args.source_frames,args.baseline_id_frames,args.candidate_id_frames,args.overlay_dir)
    c['baselineOffsetsMm']=offsets_at_capture(json.loads(args.baseline_profile.read_text()),c['leafIds'])
    args.output.write_text(json.dumps(c,indent=2)+'\n')
    if res:args.scores.write_text(json.dumps(res,indent=2)+'\n')
