"""Reproducible Willow diagnostic on actual standard-loader pose dumps.
Input is exported evaluated meshes (tools/web/hair-contact-dump.ts), not
render-mask guesses or mesh source functions. The one observed reference's
manual coordinates are numerical only, not reference media. Orthographic
camera and head-scale are held fixed across every candidate.
"""
from pathlib import Path
import argparse,json,math
import numpy as np
from PIL import Image,ImageDraw

def measure(data,profile):
    q=profile['visibleRearTrace']; cam=profile['actualCamera']
    view=next(v for v in profile['views'] if v['time']==q['time'])
    reg=q['registration'];anchor=np.asarray(reg['crownAnchor'],float);W,H=reg['canvas'];head=reg['normalizedHeadPx']
    ref=anchor+(np.asarray(q['points'])-view['crown'])*head/(view['chinY']-view['crown'][1])
    ref_im=Image.new('L',(W,H));ImageDraw.Draw(ref_im).line([tuple(p) for p in ref],fill=255,width=1);ref=np.asarray(ref_im)
    im=Image.new('L',(W,H));draw=ImageDraw.Draw(im);count=0;yaw=math.radians(q['yawDegrees'])
    for mesh in data['meshes']:
        if mesh['kind']!='hair': continue
        vertices=np.asarray(mesh['positions'],float).reshape(-1,3);triangles=np.asarray(mesh['indices'],int).reshape(-1,3)
        if not np.isfinite(vertices).all() or len(triangles)==0 or triangles.min()<0 or triangles.max()>=len(vertices):raise ValueError('Invalid actual mesh')
        xy=np.stack([vertices[:,0]*math.cos(yaw)-vertices[:,2]*math.sin(yaw),cam['centerY']+cam['spanM']-vertices[:,1]],1)*cam['fullCanvas'][1]/(2*cam['spanM'])+np.array([cam['fullCanvas'][0]/2,0])
        xy=anchor+(xy-np.asarray(cam['crown']))*head/cam['crownChinPx'];count+=1
        for tri in xy[triangles]: draw.polygon([tuple(p) for p in tri],fill=255)
    if not count:raise ValueError('No actual hair primitives')
    arr=np.asarray(im);rows=[];delta=[]
    for y in range(int(anchor[1]),H):
        rr=np.flatnonzero(ref[y]);aa=np.flatnonzero(arr[y])
        if len(rr) and len(aa):rows.append(y);delta.append(int(aa.max())-int(rr.max()))
    observed=sum(bool(ref[y].any()) for y in range(int(anchor[1]),H))
    if not rows:raise ValueError('No overlapping observed projected rows')
    def report(sel):
        z=np.asarray(delta)[sel]
        return {'rows':int(len(z)),'mean_abs_horizontal_pixels':float(np.abs(z).mean()) if len(z) else None,'mean_signed_horizontal_pixels':float(z.mean()) if len(z) else None}
    rows=np.asarray(rows)
    return {'hair_solids':count,'reference_rows':observed,'matched_rows':len(rows),'diagnostic':q['description'],'all':report(rows>=0),'upper':report(rows<200),'middle':report((rows>=200)&(rows<325)),'lower':report(rows>=325)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pose_dumps',nargs='+',type=Path);args=p.parse_args()
    profile=json.loads((Path(__file__).resolve().parents[2]/'scratch/willow/profile/hair-film-observed.json').read_text())
    for path in args.pose_dumps:
        result=measure(json.loads(path.read_text()),profile);print(json.dumps({'asset_pose':path.name,**result},ensure_ascii=False))
