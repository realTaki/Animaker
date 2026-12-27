"""Exact held source only after candidate freeze. No fitting or writes to candidates."""
from pathlib import Path
import json,hashlib,time,sys
import numpy as np
from PIL import Image
from confidence_core import normalize,registration,score,project
from prepare import SETS,segment,tile
from configuration import run_directory, paths, sha, validate_known_inputs
D=run_directory()
INPUTS=paths()
LUM=INPUTS['face_truth_root']
def readmask(p):return np.asarray(Image.open(p).convert('L'))>127

def held_source(name):
    validate_known_inputs(name)
    if name=='face_shell':
        front=readmask(LUM/'fit_horizontal/face_bare/mask-p000-ep000.png')
        angles=[(a,0) for a in [-157.5,-112.5,-67.5,-30,-22.5,22.5,30,67.5,112.5,157.5]]
        raws=[]; paths=[LUM/'fit_horizontal/face_bare/mask-p000-ep000.png']
        for a,b in angles:
            lab=('m' if a<0 else 'p')+f'{int(abs(a)):03d}'+('d5' if abs(a)%1 else '')
            path=LUM/'held_yaw/face_bare'/f'mask-{lab}-ep000.png'
            paths.append(path);raws.append(readmask(path))
        lineage={'source_mask_sha256':[sha(p) for p in paths], 'camera_receipt_sha256':sha(LUM/'camera-and-source-receipt.json')}
    else:
        import tail_renderer as kr
        front=readmask(INPUTS['tail_front_mask'])
        P,F=kr.private_local(INPUTS['tail_source_part'])
        angles=kr.HELD
        raws=[kr.render(P,F,a,b)[0] for a,b in angles]
        lineage={'source_part_sha256':sha(INPUTS['tail_source_part']), 'source_raster_sha256':sha(Path(kr.__file__)), 'source_front_mask_sha256':sha(INPUTS['tail_front_mask']), 'rendered_held_mask_sha256':[hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest() for m in raws]}
    reg=registration(front)
    masks=[normalize(m,reg,b) for m,(a,b) in zip(raws,angles)]
    return angles,masks,reg,lineage

def aggregate(vals):
    ious=[r['iou'] for r in vals]
    return dict(mean_iou=float(np.mean(ious)),min_iou=min(ious),
                views=vals)
def main():
    freeze=json.loads((D/'candidate-freeze.json').read_text())
    assert all(sha(D/p)==v for p,v in freeze['files'].items())
    fit=json.loads((D/'candidates/fit-receipt.json').read_text())
    result={}
    for name,cfg in SETS.items():
        t=time.perf_counter();angles,masks,reg,lineage=held_source(name)
        gen_angles=[];gen_masks=[]
        if name=='face_shell':
            rgb=np.asarray(Image.open(cfg['path']).convert('RGB'))
            gen_angles=[(135,0),(270,0)]
            for i in (3,6):
                m=segment(tile(rgb,*cfg['shape'],i))
                gen_masks.append(normalize(m,fit[name]['generated_registration']))
        rr={'known_source_lineage':lineage,'known_source_registration':reg,'known_source_held_angles':angles,'generated_held_angles':gen_angles,'arms':{}}
        for arm,info in fit[name]['arms'].items():
            fn=D/'candidates'/f'{name}-{arm}.npz'
            assert sha(fn)==info['candidate_sha256']
            occ=np.load(fn)['occupancy']
            known=aggregate([{'angle':list(ang),**score(m,project(occ,*ang))} for m,ang in zip(masks,angles)])
            generated=aggregate([{'angle':list(ang),**score(m,project(occ,*ang))} for m,ang in zip(gen_masks,gen_angles)]) if gen_masks else None
            rr['arms'][arm]={'known_held':known,'generated_held':generated}
        ar=rr['arms']; base=ar['nominal-uniform75']['known_held'];w=ar['nominal-confidence75']['known_held'];rej=ar['nominal-reject75']['known_held']
        ce=ar['estimated-confidence75']['known_held'];ue=ar['estimated-uniform75']['known_held']
        gate={'nominal_mean_gain':w['mean_iou']>=base['mean_iou']+.01,
              'nominal_worst_nonregress':w['min_iou']>=base['min_iou']-.02,
              'nominal_vs_reject':w['mean_iou']>=rej['mean_iou']+.005,
              'estimated_mean_noninferior':ce['mean_iou']>=ue['mean_iou']-.005,
              'estimated_worst_nonregress':ce['min_iou']>=ue['min_iou']-.02}
        rr['gate']=gate;rr['passes']=all(gate.values());rr['evaluation_sec']=time.perf_counter()-t
        result[name]=rr
    (D/'evaluation'/'result.json').write_text(json.dumps(result,indent=1,allow_nan=False))
if __name__=='__main__':main()
