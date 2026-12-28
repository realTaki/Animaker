"""Exact actual three-view AI-normal evaluation; previous source and candidates unchanged."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE))
from fit import CFG,ARMS,sha,dump
from evaluate import errors,steps,rel_oracle,coverage,points,splat,matte,mean,pct,normal_from_depth,heat

E='E-predicted-split';arms=ARMS+[E]
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,type=Path);p.add_argument('--oracle-frozen',required=True,type=Path);p.add_argument('--front-frozen',required=True,type=Path);p.add_argument('--multi-frozen',required=True,type=Path);p.add_argument('--generated-front',required=True,type=Path);p.add_argument('--generated-positive',required=True,type=Path);p.add_argument('--generated-negative',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    source=json.loads((a.dataset/'truth_only'/'receipt.json').read_text());oracle=json.loads((a.oracle_frozen/'freeze.json').read_text());frontfreeze=json.loads((a.front_frozen/'freeze.json').read_text()); mult=json.loads((a.multi_frozen/'freeze.json').read_text())
    assert mult['front_freeze_sha256']==sha(a.front_frozen/'freeze.json');assert mult['input_observation_manifest_sha256']==sha(a.dataset/'observations'/'cameras.json')
    pred_rows=[frontfreeze]+mult['rows'];pred_maps=[a.generated_front,a.generated_positive,a.generated_negative]
    reg_files=[a.front_frozen/'registered-prediction.npz']+[a.multi_frozen/r['registered_name'] if r.get('registered_name') else None for r in mult['rows']]
    normal_scores=[];truths=[];source_imgs=[];prediction_imgs=[]
    for i,(row,path,reg) in enumerate(zip(pred_rows,pred_maps,reg_files)):
        assert sha(path)==row['generated_sha256'];prediction_imgs.append(Image.open(path).convert('RGB'))
        rec=source['groups']['train'][i];p=a.dataset/'truth_only'/rec['name'];assert sha(p)==rec['truth_sha256'];q=dict(np.load(p));truths.append(q);source_imgs.append(matte(q['artist_normal'],q['mask']))
        v=dict(camera=rec['camera'],eligible=row['eligible'],registration=row.get('alignment'))
        if reg is not None:
            assert sha(reg)==row['registered_sha256'];r=dict(np.load(reg));m=r['valid']&q['mask'];N=r['normal'];G=q['geom_normal'];err=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',N[m],G[m]),-1,1)))
            v.update(n=int(m.sum()),angular_mae_deg=mean(err),angular_p95_deg=float(np.quantile(err,.95)) if len(err) else None,by_part_deg={str(k):mean(np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',N[m&(q['labels']==k)],G[m&(q['labels']==k)]),-1,1)))) for k in CFG['part_ids']})
        normal_scores.append(v)
    result=dict(scope='One known HJT source with 3 actual independent ImageGen normal predictions; exact same oracle semantic masks/calibration, no hidden-back reconstruction, no new subjects or virgin held',source_npz_sha256=source['source_npz_sha256'],oracle_freeze_sha256=sha(a.oracle_frozen/'freeze.json'),front_freeze_sha256=sha(a.front_frozen/'freeze.json'),multi_freeze_sha256=sha(a.multi_frozen/'freeze.json'),normal_scores=normal_scores)
    gates={f'view_{i}_eligibility':v['eligible'] for i,v in enumerate(normal_scores)}
    gates.update({f'view_{i}_angle':v.get('angular_mae_deg') is not None and v['angular_mae_deg']<=25 for i,v in enumerate(normal_scores)})
    train=[]; held=[]; views=[]
    if mult['eligible']:
        Pworld={arm:[] for arm in arms}
        for i,(q,fr) in enumerate(zip(truths,oracle['rows'])):
            d=q['depth_m'];m=q['mask'].copy();cand={}
            for arm in arms:
                if arm!=E:
                    rec=fr['arms'][arm];path=a.oracle_frozen/rec['name']
                elif i==0:
                    rec=frontfreeze['candidate'];path=a.front_frozen/'E-predicted-split-00.npz'
                else:
                    rec=pred_rows[i]['candidate'];path=a.multi_frozen/rec['name']
                assert sha(path)==rec['sha256'];v=dict(np.load(path));cand[arm]=v;m&=v['valid']
            r=dict(camera=fr['camera'],common_pixels=int(m.sum()),source_pixels=int(q['mask'].sum()),arms={});imgs={'source':source_imgs[i]};heatmaps={}
            for arm,v in cand.items():
                z=v['depth_m'];p=errors(z,d,m);p['steps']=steps(z,d,m,q['labels']);p['relative_oracle_median_shift']=rel_oracle(z,d,m,v['component']);p['part_errors']={str(k):errors(z,d,m&(q['labels']==k)) for k in CFG['part_ids']};p.update(coverage(z,d));r['arms'][arm]=p
                imgs[arm]=matte(normal_from_depth(z,fr['camera']['scale']),v['valid']);heatmaps[arm]=heat(z,d,m);Pworld[arm].append(points(z,fr['camera']))
            train.append(r);views.append((imgs,heatmaps))
        for arm,arr in Pworld.items():Pworld[arm]=(np.concatenate([x[0] for x in arr]),np.concatenate([x[1] for x in arr]))
        heldviews=[]
        for rec in source['groups']['held']:
            p=a.dataset/'truth_only'/rec['name'];assert sha(p)==rec['truth_sha256'];q=dict(np.load(p));d=q['depth_m'];m=q['mask'].copy();pred={}
            for arm,(P,N) in Pworld.items():pred[arm]=splat(P,N,rec['camera']); m&=np.isfinite(pred[arm][0])
            r=dict(camera=rec['camera'],source_pixels=int(q['mask'].sum()),common_pixels=int(m.sum()),arms={});imgs={'source':matte(q['artist_normal'],q['mask'])};hm={}
            for arm,(z,n) in pred.items():
                p=errors(z,d,m);p.update(coverage(z,d));r['arms'][arm]=p;imgs[arm]=matte(n,np.isfinite(z));hm[arm]=heat(z,d,m)
            held.append(r);heldviews.append((imgs,hm))
        def summ(rows):
            return {arm:{k:mean([r['arms'][arm][k] for r in rows if r['arms'][arm][k] is not None]) for k in ['mae_mm','true_coverage','overdraw']} for arm in arms}
        train_sum=summ(train);held_sum=summ([held[i] for i in [0,1,6,7]]);bt=min(arms[:2],key=lambda k:train_sum[k]['mae_mm']);bh=min(arms[:2],key=lambda k:held_sum[k]['mae_mm'])
        result.update(train=train,held=held,train_equal_view_mean=train_sum,held_near_equal_view_mean=held_sum,best_silhouette_train=bt,best_silhouette_held=bh)
        gates.update(train_depth=pct(train_sum[bt]['mae_mm'],train_sum[E]['mae_mm'])>=.25,held_depth=pct(held_sum[bh]['mae_mm'],held_sum[E]['mae_mm'])>=.15,held_coverage=held_sum[E]['true_coverage']>=held_sum[bh]['true_coverage']-.03,held_overdraw=held_sum[E]['overdraw']<=held_sum[bh]['overdraw']+.03)
    result['gates']=gates;result['passed']=all(gates.values());result['elapsed_s']=time.perf_counter()-start
    dump(a.output/'result.json',result)
    # One concise public-facing comparison: actual matte source, actual generated output (downsampled),
    # actual estimated surfaces, not source normals or raw source geometry. Point-rendering artifacts intentional.
    tile=184;cols=['source',ARMS[0],ARMS[3],E];cw=tile+5;W=max(1070,124+len(cols)*cw);H=80+2*(tile+10)+(5*(tile+9)+52 if mult['eligible'] else 44)
    im=Image.new('RGB',(W,H),(20,24,31));dr=ImageDraw.Draw(im);fp='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';f=ImageFont.truetype(fp,14);small=ImageFont.truetype(fp,12);ff=ImageFont.truetype(fp,23)
    dr.text((12,7),'Q2/e9 | Genuine generated normals → visible geometry',font=ff,fill=(238,241,245))
    dr.text((12,38),'Actual HJT source, 3 independent ImageGen calls, unchanged fixed camera, oracle semantic masks',font=f,fill=(195,204,215))
    for i,ns in enumerate(normal_scores):
        for j,img in enumerate([source_imgs[i],prediction_imgs[i]]):
            x=124+i*(2*cw)+j*cw
            if x+tile>W:continue
    # Top block: three columns source / generated pairs as two rows, each with actual metrics.
    for i,(ss,pp,ns) in enumerate(zip(source_imgs,prediction_imgs,normal_scores)):
        x=124+i*2*cw
        if x+tile>W:x=124+i*cw
        # consistent 3 columns spread across normal block
        x=124+i*cw
        dr.text((x,61),f"yaw {ns['camera']['yaw_deg']:+g}°",font=small,fill=(234,237,244))
        im.paste(ss.resize((tile,tile),Image.Resampling.LANCZOS),(x,80))
        im.paste(pp.resize((tile,tile),Image.Resampling.LANCZOS),(x,80+tile+10))
        xlab=124+3*cw+9; ylab=100+i*102
        align=ns.get('registration') or {}
        dr.multiline_text((xlab,ylab),f"yaw {ns['camera']['yaw_deg']:+g}°\nIoU {align.get('selected_actual_iou',0):.3f} / valid {align.get('valid_fraction',0):.3f}\nNormal angle {ns.get('angular_mae_deg',0):.2f}°",font=f,fill=(232,237,245),spacing=5)
    dr.text((8,80+tile//2),'Source RGB',font=f,fill=(230,235,242));dr.text((8,80+tile+10+tile//2),'AI normal map',font=f,fill=(230,235,242))
    yy=80+2*(tile+10)
    if mult['eligible']:
        names=['Actual source','Silhouette hull-front','Oracle split normals','AI split normals']
        for j,name in enumerate(names):dr.text((124+j*cw,yy),name,font=small,fill=(237,240,245))
        yy+=16
        shown=[('Train 0°',views[0][0]),('Train +45°',views[1][0]),('Train −45°',views[2][0]),('Held +22.5°',heldviews[0][0]),('Held +15° / +20°',heldviews[6][0])]
        for label,row in shown:
            dr.multiline_text((7,yy+tile//2-14),label,font=small,fill=(230,235,242))
            for j,arm in enumerate(cols):im.paste(row[arm].resize((tile,tile),Image.Resampling.LANCZOS),(124+j*cw,yy))
            yy+=tile+9
        dr.text((12,yy+4),f"3-view observed MAE: hull {train_sum[ARMS[0]]['mae_mm']:.2f} mm • true norm {train_sum[ARMS[3]]['mae_mm']:.2f} • AI {train_sum[E]['mae_mm']:.2f}    |    Held near: {held_sum[E]['mae_mm']:.2f} mm",font=f,fill=(234,237,245))
        dr.text((12,yy+24),f"Fixed gates {sum(gates.values())}/{len(gates)} {'PASS' if result['passed'] else 'REJECT'} • camera-aligned points only; no closed or editable production mesh",font=f,fill=(230,236,245))
    else:dr.text((10,yy+9),'Generated map eligibility failed; no full three-view reconstruction scored.',font=f,fill=(236,227,230))
    im.save(a.output/'actual-ai-multiview-normal-comparison.jpg',quality=91)
    print(json.dumps({k:result[k] for k in ['normal_scores','train_equal_view_mean','held_near_equal_view_mean','gates','passed'] if k in result},indent=2,allow_nan=False))
if __name__=='__main__':main()
