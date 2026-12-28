from pathlib import Path
import json,hashlib,time
import numpy as np
from confidence_core import normalize,registration,project,score
D=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(m,p):
    a=score(m,p);gap=np.zeros_like(m)
    for j,row in enumerate(m):
        xs=np.flatnonzero(row)
        if len(xs):gap[j,xs[0]:xs[-1]+1]=~row[xs[0]:xs[-1]+1]
    a['horizontal_gap_px']=int(gap.sum());a['false_filled_gap_px']=int((gap&p).sum())
    return a
def aggregate(vals):
    mean=lambda key:float(np.mean([v[key] for v in vals if v[key] is not None]))
    n=sum(v['horizontal_gap_px'] for v in vals);f=sum(v['false_filled_gap_px'] for v in vals)
    return {'mean_iou':mean('iou'),'min_iou':min(v['iou']for v in vals),
            'mean_fp':mean('false_positive_over_target'),'mean_fn':mean('false_negative_over_target'),
            'mean_contour_px':mean('contour_mean_px'),'gap_total':n,'gap_filled':f,
            'gap_fill_rate':float(f/n) if n else None,'views':vals}
def main():
    start=time.perf_counter();freeze=json.loads((D/'candidate-freeze.json').read_text())
    assert all(sha(D/k)==v for k,v in freeze['files'].items()) and not list((D/'evaluation').iterdir())
    from source_capture import source,render,HELD
    p,f,scale,meta=source()
    rr=json.loads((D/'source-preflight.json').read_text());assert meta==rr['source']
    true_front=render(p,f,scale,0,0)[0];reg=registration(true_front)
    raw=[render(p,f,scale,*a)[0] for a in HELD]
    masks=[normalize(m,reg,a[1]) for m,a in zip(raw,HELD)]
    rec=json.loads((D/'candidates/fit-receipt.json').read_text());results={}
    for n,a in rec['arms'].items():
        q=D/'candidates'/f'{n}.npz';assert sha(q)==a['sha256']
        occ=np.load(q)['occupancy']
        results[n]=aggregate([{'angle':list(ang),**metrics(m,project(occ,*ang))} for m,ang in zip(masks,HELD)])
    a,b,c,d=[results[n] for n in ['strict','uniform75','local75','band75']]
    fn_headroom=c['mean_fn']-b['mean_fn']
    gate={'mean_vs_local':d['mean_iou']>=c['mean_iou']-.01,
          'min_vs_local':d['min_iou']>=c['min_iou']-.02,
          'fn_rescue':fn_headroom>0 and d['mean_fn']<=c['mean_fn']-.25*fn_headroom,
          'fn_vs_global':d['mean_fn']<=b['mean_fn']+.05,
          'fp_vs_global':d['mean_fp']<=.75*b['mean_fp'],
          'gap_vs_global_and_local':d['gap_total']>=40 and d['gap_fill_rate']<=min(b['gap_fill_rate'],c['gap_fill_rate']+.10)}
    out={'source_preflight_sha256':sha(D/'source-preflight.json'),'source_registration':reg,
         'held_angles':HELD,'held_mask_sha256':[hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest()for m in raw],
         'held':results,'gate':gate,'passed':all(gate.values()),'elapsed_sec':time.perf_counter()-start}
    with (D/'evaluation/result.json').open('x')as fp:json.dump(out,fp,indent=1,allow_nan=False)
if __name__=='__main__':main()
