"""One-shot generated-normal stage evaluation only after fit eligibility freeze."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fit import CFG,ARMS,sha,dump
from evaluate import matte,heat,normal_from_depth,errors,coverage,steps,rel_oracle,points,splat,mean,pct

def main():
    p=argparse.ArgumentParser();p.add_argument('--generated',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--oracle-frozen',type=Path,required=True);p.add_argument('--predicted-frozen',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    receipt=json.loads((a.predicted_frozen/'freeze.json').read_text());assert sha(a.generated)==receipt['generated_sha256']
    source_rec=json.loads((a.dataset/'truth_only'/'receipt.json').read_text());front=source_rec['groups']['train'][0];p=a.dataset/'truth_only'/front['name'];assert sha(p)==front['truth_sha256'];truth=dict(np.load(p));t=truth['depth_m'];cam=front['camera']
    result=dict(scope='Actual one-shot generated camera-space normal prediction from source RGB; known mask/semantic segmentation/cameras and earlier silhouettes are oracle; previously exposed held orientations',generated_sha256=sha(a.generated),predicted_freeze_sha256=sha(a.predicted_frozen/'freeze.json'),eligibility=receipt.get('eligible',False),registration=receipt.get('alignment'),oracle_freeze_sha256=sha(a.oracle_frozen/'freeze.json'))
    source=matte(truth['artist_normal'],truth['mask']);raw=Image.open(a.generated).convert('RGB')
    if 'registered_sha256' in receipt:
        p=a.predicted_frozen/'registered-prediction.npz';assert sha(p)==receipt['registered_sha256'];q=dict(np.load(p));valid=q['valid']&truth['mask'];N=q['normal']; gt=truth['geom_normal'];ang=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',N[valid],gt[valid]),-1,1)))
        result['normal_angular_error_deg']={'n':int(valid.sum()),'mae':mean(ang),'p95':float(np.quantile(ang,.95)) if len(ang) else None,'by_part':{str(k):mean(np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',N[valid&(truth['labels']==k)],gt[valid&(truth['labels']==k)]),-1,1)))) for k in CFG['part_ids']}}
        encoded=np.clip((N*.5+.5)*255,0,255).astype(np.uint8);encoded[~valid]=[0,0,0];normimg=Image.fromarray(encoded)
    else: normimg=None
    result['gates']={'registration':result['eligibility'],'angular_mae':result.get('normal_angular_error_deg',{}).get('mae') is not None and result['normal_angular_error_deg']['mae']<=25}
    if receipt['eligible']:
        fr=json.loads((a.oracle_frozen/'freeze.json').read_text());row=fr['rows'][0]; arms=ARMS+['E-predicted-split']; paths={arm:a.oracle_frozen/row['arms'][arm]['name'] for arm in ARMS}; paths[arms[-1]]=a.predicted_frozen/'E-predicted-split-00.npz'
        cand={}
        for arm,path in paths.items():
            assert sha(path)==(receipt['candidate']['sha256'] if arm==arms[-1] else row['arms'][arm]['sha256']);cand[arm]=dict(np.load(path))
        common=truth['mask'].copy()
        for v in cand.values():common&=v['valid']
        train={};imgs={}; world={}
        for arm,v in cand.items():
            d=v['depth_m']; z=errors(d,t,common);z['relative_oracle_median_shift']=rel_oracle(d,t,common,v['component']);z['steps']=steps(d,t,common,truth['labels']);z['part_errors']={str(k):errors(d,t,common&(truth['labels']==k)) for k in CFG['part_ids']};train[arm]=z
            imgs[arm]=matte(normal_from_depth(d,cam['scale']),v['valid']); world[arm]=points(d,cam)
        held=[];held_images=[]
        for i in [0,1,6,7]:
            h=source_rec['groups']['held'][i]; path=a.dataset/'truth_only'/h['name'];assert sha(path)==h['truth_sha256'];q=dict(np.load(path));tgt=q['depth_m'];m=q['mask'].copy(); pr={}
            for arm,(P,N) in world.items():pr[arm]=splat(P,N,h['camera']);m&=np.isfinite(pr[arm][0])
            hh={'camera':h['camera'],'common_pixels':int(m.sum()),'source_pixels':int(q['mask'].sum()),'arms':{}}; hhimg={'source':matte(q['artist_normal'],q['mask'])}
            for arm,(d,n) in pr.items():
                info=errors(d,tgt,m);info.update(coverage(d,tgt));hh['arms'][arm]=info;hhimg[arm]=matte(n,np.isfinite(d))
            held.append(hh);held_images.append(hhimg)
        result.update(train=train,held=held,front_common_pixels=int(common.sum()))
        near={arm:{k:mean([r['arms'][arm][k] for r in held if r['arms'][arm][k] is not None]) for k in ['mae_mm','true_coverage','overdraw']} for arm in arms}
        E=arms[-1];bt=min(arms[:2],key=lambda arm:train[arm]['mae_mm']);bh=min(arms[:2],key=lambda arm:near[arm]['mae_mm'])
        result['near_equal_view_mean']=near;result['better_silhouette_train']=bt;result['better_silhouette_held']=bh
        result['gates'].update(observed_depth=pct(train[bt]['mae_mm'],train[E]['mae_mm'])>=.25,held_depth=pct(near[bh]['mae_mm'],near[E]['mae_mm'])>=.15,held_coverage=near[E]['true_coverage']>=near[bh]['true_coverage']-.03,held_overdraw=near[E]['overdraw']<=near[bh]['overdraw']+.03)
    result['passed']=all(result['gates'].values())
    dump(a.output/'result.json',result)
    # Ordinary renders + actual generated map; do not expose source real normal map.
    tile=230;labels=['Actual source RGB','Actual ImageGen output','Registered AI map'];tops=[source,raw,normimg if normimg is not None else Image.new('RGB',(320,320),(35,39,47))]
    rows=1+(3 if receipt['eligible'] else 0)
    w=1200; height=88+rows*(tile+30)+65
    im=Image.new('RGB',(w,height),(21,25,32));draw=ImageDraw.Draw(im);fp='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';f=ImageFont.truetype(fp,15);ff=ImageFont.truetype(fp,23);small=ImageFont.truetype(fp,13)
    draw.text((12,8),'Q2/e9: one actual AI normal-map prediction',font=ff,fill=(235,239,245))
    draw.text((12,39),'Exact source front • one stochastic generation • bounded similarity alignment • oracle masks and camera',font=f,fill=(191,202,216))
    for j,(lab,img) in enumerate(zip(labels,tops)):
        x=20+j*(tile+10);draw.text((x,68),lab,font=f,fill=(231,235,242));im.paste(img.resize((tile,tile)),(x,88))
    ainfo=result.get('registration') or {};err=result.get('normal_angular_error_deg',{})
    lines=[f"Eligible: {receipt['eligible']}",f"Silhouette IoU: {ainfo.get('selected_actual_iou',0):.3f}",f"Valid normal fraction: {ainfo.get('valid_fraction',0):.3f}",f"Angular MAE: {err.get('mae')}",f"All fixed gates: {result['passed']}"]
    draw.multiline_text((760,120),'\n'.join(lines),font=f,fill=(234,239,246),spacing=13)
    if receipt['eligible']:
        cols=['source',ARMS[0],ARMS[3],ARMS[4],arms[-1]]; lab2=['Actual source','Hull-front','Oracle geom. normal','Oracle artist normal','AI-predicted normal']
        allrows=[{'source':source,**imgs},held_images[0],held_images[2]];rowlabels=['Observed 0°','Held +22.5°','Held +15° / +20°']
        for k,(rr,rowlab) in enumerate(zip(allrows,rowlabels)):
            y=88+(k+1)*(tile+30);draw.text((12,y),rowlab,font=small,fill=(219,225,234))
            for j,(arm,lab) in enumerate(zip(cols,lab2)):
                x=12+j*(tile+5)
                draw.text((x,y+15),lab,font=small,fill=(232,235,241));im.paste(rr[arm].resize((tile,tile-3)),(x,y+30))
    im.save(a.output/'actual-ai-normal-stage.jpg',quality=90)
    print(json.dumps({k:result[k] for k in ['registration','normal_angular_error_deg','gates','passed'] if k in result},indent=2,allow_nan=False))
if __name__=='__main__':main()
