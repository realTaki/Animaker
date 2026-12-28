"""One image-generated normal prior; fixed Manju B outer/pose/root/back."""
import argparse,hashlib,json,importlib.util,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt,map_coordinates
from scipy.optimize import lsq_linear
from geometry import RAD,NTH
from fit import vnorm
from evaluate import gates
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('mf',ROOT/'manju-fit.py');mf=importlib.util.module_from_spec(spec);spec.loader.exec_module(mf)
def true_near(k,M):
    a=M[str(k)][0];n=np.cross(a[0],a[1]);return n/np.linalg.norm(n)
mf.depth_direction=true_near
def init(a):
    # Exact one image-generated prior, no alternative. Do not use held source to align.
    fr=json.load(open(ROOT/'manju'/'freeze.json'));assert sha(ROOT/'manju'/'freeze.json')=='82690607e4c1891c0e45254fcda8d6633d19ce0500fdb8722508d4a79efa3268'
    assert sha(a.camera)==fr['cameraSHA256'] and all(sha(ROOT/k)==v for k,v in fr['files'].items())
    assert sha(a.normal)=='44cbf75249505ebc2e5907d1bc9696d69a30b767e8384d8ea490cc821927493f'
    assert sha(ROOT/'manju'/'normal-request-f044.png')=='84da0bd842f7039623ef20ebf1a0ee03197ff05c5be7ebb5e4fe617896fe46f6'
    im=Image.open(a.normal).convert('RGB');assert im.width==im.height
    im=im.resize((96,96),Image.Resampling.LANCZOS);N=np.asarray(im,float)/127.5-1
    L=np.linalg.norm(N,axis=-1);N/=np.maximum(L[...,None],1e-20)
    # Conservative fixed observed source silhouette plus straight root closure ONLY for normal evidence mask.
    m=Image.new('L',(96,96),0);dr=ImageDraw.Draw(m)
    dr.polygon([(x-70,y-205) for x,y in mf.O['44']['arc']],fill=255)
    mask=(np.asarray(m)>0);dist=distance_transform_edt(mask)
    M=mf.cams(a.camera);A=M['44'][0];right=A[0]/np.linalg.norm(A[0]);up=-A[1]/np.linalg.norm(A[1]);near=true_near(44,M);R=np.stack([right,up,near])
    assert near[0]>.60 and near[1]<-.75 and np.max(np.abs(R@R.T-np.eye(3)))<1e-10
    mesh=np.load(ROOT/'manju'/'B-private.npz');P,F=mesh['P'],mesh['I'];p=mf.proj(P,44,M);VN=vnorm(P,F);scale=np.linalg.norm(A[0])
    return M,P,F,p,VN,scale,R,near,N,L,dist,im,mask
def interp(im,q):
    # Camera source pixels continuous; normal resampled once onto original 96x96 pixel grid.
    return map_coordinates(im,np.stack([q[:,1]-205-.5,q[:,0]-70-.5]),order=1,mode='constant',cval=0)
def samples(N,L,dist,q):
    n=np.stack([interp(N[...,k],q) for k in range(3)],axis=-1);l=interp(L,q);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20)
    ok=(interp(dist,q)>=3)&(l>=.75)&(l<=1.25)&(n[:,2]>=.30)
    return n,ok,l
def svg_glb(path,P,F):
    # Standalone original candidate; units normalized H=1, positive-side local geometry.
    # Exact position data Float32 in local candidate; no source asset geometry included.
    import struct
    P=np.asarray(P/1000,dtype='<f4');N=np.asarray(vnorm(P.astype(float),F),dtype='<f4');F=np.asarray(F,dtype='<u2').ravel()
    data=b'';views=[]
    for x,target in [(P,34962),(N,34962),(F,34963)]:
        while len(data)%4:data+=b'\0'
        views.append(dict(buffer=0,byteOffset=len(data),byteLength=x.nbytes,target=target));data+=x.tobytes()
    while len(data)%4:data+=b'\0'
    j=dict(asset=dict(version='2.0',generator='Animake Q2/e11 original ear study'),buffers=[dict(byteLength=len(data))],bufferViews=views,accessors=[dict(bufferView=0,componentType=5126,count=len(P),type='VEC3',min=P.min(0).tolist(),max=P.max(0).tolist()),dict(bufferView=1,componentType=5126,count=len(N),type='VEC3'),dict(bufferView=2,componentType=5123,count=len(F),type='SCALAR')],meshes=[dict(name='original_closed_ear',primitives=[dict(attributes=dict(POSITION=0,NORMAL=1),indices=2,mode=4)])],nodes=[dict(name='Original_closed_ear',mesh=0)],scenes=[dict(nodes=[0])],scene=0)
    raw=json.dumps(j,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4);path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(raw)+8+len(data))+struct.pack('<II',len(raw),0x4e4f534a)+raw+struct.pack('<II',len(data),0x004e4942)+data)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--normal',type=Path,required=True);ap.add_argument('--camera',type=Path,required=True);ap.add_argument('--source-dir',type=Path,required=True);ap.add_argument('--strict-gate',type=Path,required=True);a=ap.parse_args()
    assert sha(a.strict_gate)=='4204fede715e5206901397319e660751fbf72c2168a40cf807ad2c4418ff2a9c'
    sp=importlib.util.spec_from_file_location('strict',a.strict_gate);strict=importlib.util.module_from_spec(sp);sp.loader.exec_module(strict)
    proto=json.load(open(ROOT/'normal-prereg.json'))
    M,P,F,p,VN,scale,R,near,N,L,dist,resampled,mask=init(a);out=ROOT/'normal';out.mkdir(exist_ok=False)
    n,ok,norm=samples(N,L,dist,p)
    # All editable front rings up to .86 inclusive. Exclude poles as predeclared; fixed rim .96,1, back.
    front=np.arange(1,1+5*NTH)
    allowed=front[ok[front]&((VN[front]@near)>=.30)]
    free=np.asarray(allowed);free_set=set(free.tolist());idx={v:i for i,v in enumerate(free)}
    E=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[0,2]]]),axis=1),axis=0)
    incident=E[np.isin(E[:,0],free)|np.isin(E[:,1],free)]
    mid=p[incident].mean(1);nn,nok,nlens=samples(N,L,dist,mid)
    # Outer front rings and pole are anchored and may contribute reliable observed neighbor evidence.
    is_front=np.arange(len(P))<=1+7*NTH-1
    valid=nok&is_front[incident].all(1)&((VN[incident]@near)>=.30).all(1)
    report=dict(scope='one inferred normal prior, no normal ground truth',normalInputSHA256=sha(a.normal),normalInputDimensions=list(Image.open(a.normal).size),normalProtocolSHA256=sha(ROOT/'normal-prereg.json'),manjuFreezeSHA256=sha(ROOT/'manju'/'freeze.json'),candidateInputSHA256=sha(ROOT/'manju'/'B-private.npz'),normalCropSHA256=sha(ROOT/'manju'/'normal-request-f044.png'),sourceCameraSHA256=sha(a.camera),cameraFrame=dict(right=R[0].tolist(),up=R[1].tolist(),towards=near.tolist(),scalePixPerUnit=float(scale)),eligibleVertices=int(len(free)),evidenceEdges=int(valid.sum()),incidentEdges=int(len(incident)),sourceROIValidPixels=int(((dist>=3)&(L>=.75)&(L<=1.25)&(N[...,2]>=.30)).sum()),sourceROIPixels=int((dist>=3).sum()),normalRawMagnitudeRange=[float(L[dist>=3].min()),float(L[dist>=3].max())],alignmentReview='Single actual generated image has broadly registered helix/concha and lobe, but extraneous face/background gradients and uncertain normals; conservative source region excludes outside gradients. No warp or source depth.')
    if len(free)<20 or valid.sum()<35:
        report['abstained']=True;report['reason']='insufficient eligible normal support';(out/'result.json').write_text(json.dumps(report,indent=2));print(report);return
    def row(i,j):
        r=np.zeros(len(free));
        if i in idx:r[idx[i]]-=1
        if j in idx:r[idx[j]]+=1
        return r
    dpx=p[incident[:,1]]-p[incident[:,0]];oldZ=(P[incident[:,1]]-P[incident[:,0]])@near
    desired=(-nn[:,0]*dpx[:,0]+nn[:,1]*dpx[:,1])/np.maximum(nn[:,2],1e-20)/scale
    obsD=desired[valid]-oldZ[valid];obR=np.stack([row(i,j) for i,j in incident[valid]])
    RR=[obR];yy=[obsD]
    # Fixed every-incident-edge gradient preservation; numerical regularization relative to actual source scale.
    RR.append(np.stack([row(i,j) for i,j in incident])*.35);yy.append(np.zeros(len(incident)))
    # Delta Laplacian of actual mesh adjacency, anchored neighbors zero.
    adj=[set() for _ in P]
    for i,j in E:adj[i].add(j);adj[j].add(i)
    Rlap=[]
    for i in free:
        r=np.zeros(len(free));r[idx[i]]=1
        for j in adj[i]:
            if j in idx:r[idx[j]]-=1/len(adj[i])
        Rlap.append(r)
    RR.extend([np.array(Rlap)*.18,np.eye(len(free))*.22]);yy.extend([np.zeros(len(free)),np.zeros(len(free))])
    start=time.monotonic();sol=lsq_linear(np.concatenate(RR),np.concatenate(yy),bounds=(-12,12),tol=1e-10,max_iter=150)
    delta=np.zeros(len(P));delta[free]=sol.x;Q=P+delta[:,None]*near
    # Verify no contour/outer/root/back movement, independently inspect actual geometry.
    PF=P[F];QF=Q[F];OG=np.cross(PF[:,1]-PF[:,0],PF[:,2]-PF[:,0]);NG=np.cross(QF[:,1]-QF[:,0],QF[:,2]-QF[:,0]);oa=np.linalg.norm(OG,axis=1);na=np.linalg.norm(NG,axis=1);dot=np.einsum('ij,ij->i',OG,NG)/(oa*na)
    g0=gates(P,F,strict);g1=gates(Q,F,strict)
    VQ=vnorm(Q,F)
    def ang(X):return np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',X[free]@R.T,n[free]),-1,1)))
    a0=ang(VN);a1=ang(VQ);e0=float(np.sqrt(np.mean(obsD**2)));e1=float(np.sqrt(np.mean((obR@sol.x-obsD)**2)))
    check0=[mf.contour_error(P,k,M) for k in mf.OBS['check']];check1=[mf.contour_error(Q,k,M) for k in mf.OBS['check']]
    sm=lambda R:float(np.mean([r['visibleSupportMAE'] for r in R]));rm=lambda R:float(np.mean([r['rootMeanPx'] for r in R]))
    pe=float(np.max(np.abs(mf.proj(Q,44,M)-p)));fixed=np.ones(len(P),bool);fixed[free]=False
    newg=dict(geometry=g1,base=g0,verticesMoved=int(np.count_nonzero(delta)),maxDeltaHeadHeight=float(np.abs(delta).max()/1000),maxProjectedF44ChangePx=pe,fixedAllExact=bool(np.array_equal(Q[fixed],P[fixed])),rootExact=bool(np.array_equal(Q[[mf.UP,mf.LO]],P[[mf.UP,mf.LO]])),minOldNewFacetNormalDot=float(dot.min()),minAreaRatio=float((na/oa).min()),inferredNormalAngularErrorBeforeDeg=float(a0.mean()),inferredNormalAngularErrorAfterDeg=float(a1.mean()),inferredNormalAngularP95Before=float(np.quantile(a0,.95)),inferredNormalAngularP95After=float(np.quantile(a1,.95)),inferredGradientRMSBefore=e0,inferredGradientRMSAfter=e1,sourceCheckBefore=check0,sourceCheckAfter=check1,sourceCheckSupportBefore=sm(check0),sourceCheckSupportAfter=sm(check1),sourceCheckRootBefore=rm(check0),sourceCheckRootAfter=rm(check1),solver=dict(status=int(sol.status),cost=float(sol.cost),optimality=float(sol.optimality),iterations=int(sol.nit),secs=time.monotonic()-start))
    G=dict(inputSupport=True,closedStrictTopology=g1['pass_'],fixedBoundaryAndProjection=bool(newg['fixedAllExact'] and newg['rootExact'] and pe<=1e-8),physicalFacetGate=bool(dot.min()>=.5 and (na/oa).min()>=.30),inferredNormalGain=bool(a1.mean()<=.9*a0.mean()),inferredGradientGain=bool(e1<=.9*e0),sourceContourNonregress=bool(sm(check1)<=sm(check0)+.75))
    report.update(abstained=False,metrics=newg,gates=G,overallNumeric=all(G.values()))
    np.savez_compressed(out/'D-private.npz',P=Q,I=F,delta=delta,free=free)
    svg_glb(out/'D-closed-original-ear.glb',Q,F)
    report['actualGLBSHA256']=sha(out/'D-closed-original-ear.glb');report['candidateSHA256']=sha(out/'D-private.npz')
    # Actual stored Float32 GLB re-read independently enough to bind actual topology (candidate not source asset).
    import struct
    b=(out/'D-closed-original-ear.glb').read_bytes();length=struct.unpack_from('<I',b,12)[0];J=json.loads(b[20:20+length]);arr=b[28+length:]
    A=[]
    for i,t in enumerate(['<f4','<f4','<u2']):
        bv=J['bufferViews'][i];ac=J['accessors'][i];A.append(np.frombuffer(arr,dtype=t,count=ac['count']*(3 if i<2 else 1),offset=bv['byteOffset']).copy().reshape((-1,3)))
    report['GLBReadback']=dict(PMatches=bool(np.array_equal(A[0],np.asarray(Q/1000,dtype='<f4'))),IMatches=bool(np.array_equal(A[2],F)),NFinite=bool(np.isfinite(A[1]).all()),normalMaxUnitError=float(np.max(np.abs(np.linalg.norm(A[1],axis=1)-1))),physical=gates(A[0].astype(float)*1000,A[2].astype(int),strict))
    (out/'result.json').write_text(json.dumps(report,indent=2))
    # compact single normal input/result/readable source/clay board.
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19);canvas=Image.new('RGB',(1160,950),(25,29,39));dd=ImageDraw.Draw(canvas)
    dd.text((12,10),'Q2/e11 | One inferred normal prior, anchored physical ear relief',font=bold,fill='white')
    source=Image.open(ROOT/'manju'/'normal-request-f044.png');prior=Image.open(a.normal).convert('RGB')
    canvas.paste(source.resize((225,225)),(15,65));canvas.paste(prior.resize((225,225)),(245,65));m=Image.fromarray(np.uint8(dist>=3)*255);canvas.paste(m.resize((225,225)).convert('RGB'),(475,65))
    for x,l in [(15,'Actual f44 source'),(245,'Generated normal PRIOR'),(475,'Conservative source mask')]:dd.text((x,42),l,font=font,fill='white')
    dd.multiline_text((716,65),f'Frozen B outer / back / roots exact\n{len(free)} editable interior vertices\n{valid.sum()} observed edges\nPrior angular {a0.mean():.1f}° → {a1.mean():.1f}°\nSource support {sm(check0):.2f} → {sm(check1):.2f}px\nNo true source normals / depth',font=font,fill='white',spacing=12)
    frames=[44,56,66,204,210];w=225;h=200
    for j,k in enumerate(frames):
        src=Image.open(a.source_dir/f'f{k:03d}.png');xy=np.asarray(mf.O[str(k)]['arc']);c=(xy.min(0)+xy.max(0))/2;box=(int(c[0]-48),int(c[1]-42),int(c[0]+48),int(c[1]+42));x=j*w+15
        for row,(label,im) in enumerate([('Actual source',src),('B contour only',mf.clay(P,F,k,M)),('D integrated',mf.clay(Q,F,k,M))]):
            y=320+row*h;dd.text((x,y),f'{label} f{k}',font=font,fill='white');canvas.paste(im.crop(box).resize((200,175),Image.Resampling.LANCZOS),(x,y+22))
    canvas.save(out/'actual-normal-relief-board.jpg',quality=94)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
