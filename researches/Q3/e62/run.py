"""Controlled numeric repair; see frozen protocol. Run with path to original FBX."""
from native import read,inventory
from render_native_subset import Camera,raster
from strict_crossing_gate import cross_exact
import numpy as np
from itertools import combinations
from pathlib import Path
import sys,json,hashlib
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent
def main(fbx,out):
    out.mkdir(exist_ok=True,parents=True); sel=read(fbx); cc=inventory(sel); P,F,T,_=sel['Hair_back']
    comps=sorted([c for c in cc if c['tri'] in (264,322) and not c['boundaryEdges']],key=lambda c:c['root'])
    assert len(comps)==6
    locks=[]; ff=[]; weights=[]; selected=set(); gids=[]
    # Preserve native vertices and face indices under every arm.
    for c in comps:
        faces=[F[i] for i in c['rawFaceIndices']]; tri=np.array([[a[0],a[i],a[i+1]] for a in faces for i in range(1,len(a)-1)])
        v,idx=np.unique(tri,return_inverse=True); q=P[v]; locks.append(q);ff.append(idx.reshape(-1,3))
        ids=np.flatnonzero(np.isin(T,v).all(1)); assert np.array_equal(T[ids],tri);selected.update(ids.tolist());gids.append(ids)
        weights.append(((max(q[:,1])-q[:,1])/np.ptp(q[:,1]))**2)
    n=len(locks); rest=T[[i for i in range(len(T)) if i not in selected]]
    hostP=[P];hostF=[rest];off=len(P)
    for name in ['Body','Hair_front','Hair_side','Hair_ahoge','dog_ear']:
        h,_,f,_=sel[name];hostP.append(h);hostF.append(f+off);off+=len(h)
    hp,hf=np.vstack(hostP),np.vstack(hostF)
    base=np.array([[(-1)**i*a,b] for i,(a,b) in enumerate([(9,-13),(9,-13),(15,9),(15,9),(12,15),(12,15)])])*.001
    def deform(coeff):
        return [q+w[:,None]*np.array([a,0,b]) for q,w,(a,b) in zip(locks,weights,coeff)]
    zero=np.zeros((n,2)); init=deform(base)
    target=np.vstack(locks);center=(target.max(0)+target.min(0))*.5; size=(300,300);span=max(np.ptp(target,axis=0))*1.40
    def cam(y,p):return Camera(center,span,y,p,size)
    def idx_img(q,f,c):return raster(c(q),f,size)
    def vec(i,scale,axis):
        row=np.zeros((n,2));row[i]=scale*axis[[0,2]];return row.ravel()
    rng=np.random.default_rng(62)
    M=[];y=[]; U=[];z=[]; overlap=[]
    for angle in [180,120]:
        camera=cam(angle,0);right,_,dep=camera.axes
        tex=[idx_img(q,f,camera) for q,f in zip(locks,ff)]
        for i in range(n):
            w=weights[i];bias=rng.normal(0,.003)
            for level in [.30,.65,1.]:
                k=int(np.argmin(abs(w-level)))
                M.append(vec(i,w[k],right));y.append((locks[i][k]-init[i][k])@right+bias+rng.normal(0,.001))
        for i,j in combinations(range(n),2):
            ti,bi,di=tex[i];tj,bj,dj=tex[j]; shared=np.argwhere((ti>=0)&(tj>=0))
            if not len(shared):continue
            # Select a central pixel in the overlap, never search for a favorable gap.
            pix=tuple(shared[np.argmin(np.sum((shared-np.median(shared,axis=0))**2,axis=1))])
            def row(k,tid,bar):
                ind=ff[k][tid[pix]]; bc=bar[pix]
                return vec(k,bc@weights[k][ind],dep),bc@init[k][ind]@dep,bc@locks[k][ind]@dep
            ri,ini,orig=row(i,ti,bi); rj,inj,orjg=row(j,tj,bj)
            assert abs((orig-orjg)-(di[pix]-dj[pix]))<2e-8
            U.append(ri-rj);z.append(orig-orjg-(ini-inj)+rng.normal(0,.001))
            overlap.append([angle,i,j,len(shared)])
    A=np.linalg.lstsq(M,y,rcond=None)[0].reshape(n,2)
    B=np.linalg.lstsq(np.vstack([M,U]),np.r_[y,z],rcond=None)[0].reshape(n,2)
    stages={'native':locks,'initial':init,'A':deform(base+A),'B':deform(base+B)}
    total=0
    def contacts(qs):
        keys=set()
        for i in range(n):
            # Bounding-box subset of fixed back-hair only; original face IDs stay intact.
            low,high=qs[i].min(0),qs[i].max(0); tris=P[rest]
            mask=np.all((tris.max(1)>=low)&(tris.min(1)<=high),axis=1);idx=np.flatnonzero(mask)
            if len(idx):
                for a,b in cross_exact(qs[i],ff[i],P,rest[idx]): keys.add((i,int(a),n,int(idx[b])))
            for j in range(i):
                for a,b in cross_exact(qs[i],ff[i],qs[j],ff[j]):keys.add((i,int(a),j,int(b)))
        return keys
    crossing={k:contacts(q) for k,q in stages.items()}
    camheld=[(145,12),(-145,-12),(72,8),(177,-18)]; panels=[];views=[]
    for angle,pitch in camheld:
        c=cam(angle,pitch); hdepth=idx_img(hp,hf,c)[2]
        owners={}
        for kind,qs in stages.items():
            # Host wins exact depth ties; identical ordering in reference and candidates.
            stack=np.stack([hdepth]+[idx_img(q,f,c)[2] for q,f in zip(qs,ff)])
            idx=stack.argmax(0);idx[~np.isfinite(stack.max(0))]=-1
            owners[kind]=idx
        ref=owners['native']
        V={'angle':[angle,pitch],'pixels_per_owner':[int((ref==j).sum()) for j in range(1,n+1)]}
        for kind,mask in owners.items():
            scores=[]
            for j in range(1,n+1):
                u=np.sum((mask==j)|(ref==j))
                scores.append(float(np.sum((mask==j)&(ref==j))/u) if u else None)
            V[kind]={'macro':float(np.mean([x for x in scores if x is not None])),'owners':scores,
                       'union':float(np.sum((mask>0)&(ref>0))/np.sum((mask>0)|(ref>0)))}
        views.append(V)
        palette=np.array([[248,249,250],[98,104,115],[238,125,82],[232,176,63],[109,175,100],[100,162,211],[169,130,201],[217,126,159]],dtype=np.uint8)
        panels.append([Image.fromarray(palette[u+1]) for u in owners.values()])
    nc=crossing['native']
    res={'input_sha256':hashlib.sha256(Path(fbx).read_bytes()).hexdigest(),'native_keys':[x['root'] for x in comps],
         'triangles':[len(x) for x in ff],'parameters':12,'single_view_points':len(y),'pair_depths':len(z),'overlaps':[list(map(int,x)) for x in overlap],
         'target_other_back_components':len(cc)-n,'views':views,'summary':{}}
    for kind,q in stages.items():
        cr=crossing[kind]; delta=cr-nc
        res['summary'][kind]={'macro':float(np.mean([v[kind]['macro'] for v in views])),
            'union':float(np.mean([v[kind]['union'] for v in views])),
            'rms_mm':float(1000*np.sqrt(np.mean(np.sum((np.vstack(q)-target)**2,axis=1)))),
            'cross_pairs':len(cr),'new_pairs':len(delta),'new_between_test_locks':sum(x[2]<n for x in delta),
            'new_with_fixed_back_hair':sum(x[2]==n for x in delta)}
    a,b=[res['summary'][k] for k in ['A','B']]
    gates={'macro_gain':b['macro']>a['macro'],'per_view_noninferior':all(v['B']['macro']>=v['A']['macro']-.005 for v in views),
           'rms_lower':b['rms_mm']<a['rms_mm'],'new_crossing_not_worse':b['new_pairs']<=a['new_pairs']}
    res['gates']=gates;res['passes_all']=all(gates.values())
    (out/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    board=Image.new('RGB',(785,870),'white');d=ImageDraw.Draw(board)
    for j,label in enumerate(['Native target','Perturbed start','A: separate fits','B: + depth pairs']):d.text((196*j+5,4),label,fill='black')
    for i,row in enumerate(panels):
        for j,img in enumerate(row):board.paste(img.resize((190,190),Image.Resampling.LANCZOS),(196*j,40+204*i))
        d.text((3,23+204*i),'Held yaw %d / pitch %d'%tuple(camheld[i]),fill='#30343b')
    board.save(out/'held.png')
    print(json.dumps([res['summary'],gates,len(z)],indent=2))
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
