"""Practical Manju source-image contour/root experiment; no role mesh, no true normals."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
from geometry import mesh,NAMES,NTH,RAD
ROOT=Path(__file__).resolve().parent
OBS=json.load(open(ROOT/'manju-observations.json'));O=OBS['frames']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cams(path):
    d=json.load(open(path));F={x['frame']:x for x in d['fit']}
    p=d['common_pose'];ro,pi=np.deg2rad([p['roll_deg'],p['pitch_deg']]);c,s=np.cos(ro),np.sin(ro);a,b=np.cos(pi),np.sin(pi)
    R=(np.array([[c,-s,0],[s,c,0],[0,0,1]])@np.array([[1,0,0],[0,a,-b],[0,b,a]]))*p['scale']
    M={}
    # mesh local coords [outward x, posterior y, up z] in 1000 per normalized H.
    # prior camera uses [outward x, up y, front z] and reflects negative source side.
    X=np.array([[-1,0,0],[0,0,1],[0,-1,0]])
    for k in O:
        q=F[int(k)];t=np.deg2rad(q['yaw_deg']);A=np.array([[np.cos(t),0,-np.sin(t)],[0,1,0]])@R@X
        M[k]=(np.diag([264,-264])@A/1000,np.array([180,194])+np.array([264,-264])*np.array(q['offset']),float(q['yaw_deg']))
    return M
def proj(P,k,M):
    A,b,_=M[str(k)];return P@A.T+b
def depth_direction(k,M):
    A,b,_=M[str(k)];N=np.cross(A[0],A[1]);return -N/np.linalg.norm(N)
# Independent exterior visible posterior support directions; omit anterior/occluded circumference.
D=np.c_[np.cos(np.deg2rad(np.linspace(100,260,25))),np.sin(np.deg2rad(np.linspace(100,260,25)))]
# Anterior root anchors near the upper/lower anterior equatorial rails. No source geometry used.
UP=1+(len(RAD)-1)*NTH+12 # theta135 deg
LO=1+(len(RAD)-1)*NTH+20 # theta225 deg
def init(M):
    a=[];b=[];extent=[]
    for k in OBS['trainA']:
        z=np.asarray(O[str(k)]['arc'],float);A,B,_=M[str(k)];mid=(z.min(0)+z.max(0))/2
        a.extend(A);b.extend(mid-B);extent.append(z.max(0)-z.min(0))
    c=np.linalg.lstsq(np.asarray(a),np.asarray(b),rcond=None)[0];dx,dy=np.array(extent)[:,0];h=np.mean(np.array(extent)[:,1])/264*1000
    # Visible part is not entire ear: weak initializer from observed bounds, broad uncertainty.
    aa=np.hypot(dx,dy)/264*500
    q=np.r_[c,max(35,aa),h/2,27,25,-5,.20,0,8,12,4,2]
    lo=np.r_[c-55,25,h*.25,-65,-75,-40,-.5,-22,2,4,0,0]
    hi=np.r_[c+55,aa*2.1,h*.85,85,75,40,.55,22,25,30,12,8]
    scale=np.array([35,35,35,40,35,45,40,25,.35,15,10,15,6,4]);return q,lo,hi,scale
def fit(M,frames):
    q0,lo,hi,scales=init(M);obs={f:np.asarray(O[str(f)]['arc'])@D.T for f in frames};calls=0
    def fun(q):
        nonlocal calls;calls+=1
        P,F=mesh(q);r=[]
        for f in frames:
            p=proj(P,f,M);s=(p@D.T).max(0);t=obs[f].max(0)
            r.extend((s-t)/np.sqrt(len(D)*len(frames)))
            roots=np.array([O[str(f)]['upperRoot'],O[str(f)]['lowerRoot']])
            # Root contact weight equivalent to partial shape observations, estimated manual localization ~2-3px.
            r.extend(((p[[UP,LO]]-roots)*.32/np.sqrt(len(frames))).ravel())
        return np.r_[r,.60*(q-q0)/scales]
    st=time.monotonic();r=least_squares(fun,q0,bounds=(lo,hi),max_nfev=240,ftol=1e-9,xtol=1e-9,gtol=1e-9,x_scale=scales)
    return r.x,dict(status=int(r.status),nfev=int(r.nfev),calls=calls,cost=float(r.cost),seconds=time.monotonic()-st,parameters=dict(zip(NAMES,r.x.tolist())),initial=q0.tolist())
def outline(P,F,k,M):
    # Convex support envelope visualization (not mask of occluded back).
    from scipy.spatial import ConvexHull
    p=proj(P,k,M);return p,p[ConvexHull(p).vertices]
def contour_error(P,k,M):
    p=proj(P,k,M);src=np.asarray(O[str(k)]['arc']);s=(p@D.T).max(0);t=(src@D.T).max(0);r=np.abs(s-t)
    root=np.linalg.norm(p[[UP,LO]]-np.array([O[str(k)]['upperRoot'],O[str(k)]['lowerRoot']]),axis=1)
    return dict(frame=k,yaw=M[str(k)][2],visibleSupportMAE=float(r.mean()),maxSupport=float(r.max()),rootMeanPx=float(root.mean()),rootErrorsPx=root.tolist())
def clay(P,F,k,M):
    # Actual candidate software clay on same fixed source approximate camera into isolated transparent layer.
    p=proj(P,k,M);n=depth_direction(k,M);z=P@n
    Q=np.c_[p,z];T=P[F];a=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);v=np.zeros_like(P)
    for j in range(3):np.add.at(v,F[:,j],a)
    v/=np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-20);right=M[str(k)][0][0]/np.linalg.norm(M[str(k)][0][0]);up=-M[str(k)][0][1]/np.linalg.norm(M[str(k)][0][1]);L=-.36*right+.75*up+.78*n;L/=np.linalg.norm(L)
    rgb=np.zeros((640,360,3),np.uint8)+np.array([37,43,55],np.uint8);dep=np.full((640,360),-np.inf);fid=np.full((640,360),-1)
    for j,ids in enumerate(F):
        aa,bb,cc=Q[ids];lo=np.maximum(np.floor(Q[ids,:2].min(0)).astype(int),0);hi=np.minimum(np.ceil(Q[ids,:2].max(0)).astype(int),[359,639]);x0,y0=lo;x1,y1=hi
        if x0>x1 or y0>y1:continue
        B=np.stack([bb[:2]-aa[:2],cc[:2]-aa[:2]],axis=1)
        if abs(np.linalg.det(B))<1e-12:continue
        x,y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);w=(np.stack([x-aa[0],y-aa[1]],-1)@np.linalg.inv(B).T);u=1-w.sum(-1);zz=u*aa[2]+w[...,0]*bb[2]+w[...,1]*cc[2];s=dep[y0:y1+1,x0:x1+1];ok=(u>=-1e-9)&(w>=-1e-9).all(-1)&(zz>s)
        if not ok.any():continue
        s[ok]=zz[ok];fid[y0:y1+1,x0:x1+1][ok]=j
        N=u[ok,None]*v[ids[0]]+w[...,0][ok,None]*v[ids[1]]+w[...,1][ok,None]*v[ids[2]];N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-20)
        c=.4+.6*np.clip(N@L,0,1);rgb[y0:y1+1,x0:x1+1][ok]=np.rint(c[:,None]*[230,218,200]).astype(np.uint8)
    return Image.fromarray(rgb)
def main():
    p=argparse.ArgumentParser();p.add_argument('--camera',type=Path,required=True);p.add_argument('--source-dir',type=Path,required=True);p.add_argument('--phase',choices=['fit','eval'],required=True);p.add_argument('--strict-gate',type=Path);a=p.parse_args();M=cams(a.camera);o=ROOT/'manju';o.mkdir(exist_ok=True)
    if a.phase=='fit':
        qA,rA=fit(M,OBS['trainA']);qB,rB=fit(M,OBS['trainB'])
        files=[]
        for name,q,r in [('A',qA,rA),('B',qB,rB)]:
            P,F=mesh(q);t=o/f'{name}-private.npz';np.savez_compressed(t,P=P,I=F,parameters=q);files.append(t);t=o/f'{name}-fit-private.json';t.write_text(json.dumps(r,indent=2));files.append(t)
        freeze={'cameraSHA256':sha(a.camera),'files':{str(x.relative_to(ROOT)):sha(x) for x in files+[ROOT/'manju-fit.py',ROOT/'manju-observations.json',ROOT/'manju-protocol.json',ROOT/'geometry.py']},'sourceTrainingImages':{str(k):sha(a.source_dir/f'f{k:03d}.png') for k in OBS['trainB']}}
        (o/'freeze.json').write_text(json.dumps(freeze,indent=2));print('Manju freeze',sha(o/'freeze.json'));return
    fr=json.load(open(o/'freeze.json'));assert sha(a.camera)==fr['cameraSHA256'] and all(sha(ROOT/k)==v for k,v in fr['files'].items())
    from importlib.util import spec_from_file_location,module_from_spec
    s=spec_from_file_location('strict',a.strict_gate);strict=module_from_spec(s);s.loader.exec_module(strict)
    from evaluate import gates
    result={'scope':'historical approximate cameras; human visible contour support and root stroke endpoint fit, not true physical ear 3D. No source normals or full role contact, source hidden front boundary not fitted. Clay actual isolated closed mesh.', 'freezeSHA256':sha(o/'freeze.json'),'arms':{},'sourceImageSHA256':{str(k):sha(a.source_dir/f'f{k:03d}.png') for k in OBS['trainB']+OBS['check']}}
    A={x:np.load(o/f'{x}-private.npz') for x in 'AB'}
    for name,d in A.items():
        P,F=d['P'],d['I']
        t=[contour_error(P,f,M) for f in OBS['trainB']];h=[contour_error(P,f,M) for f in OBS['check']]
        result['arms'][name]=dict(geometry=gates(P,F,strict),trainingRendered=t,check=h,checkSupportMeanPx=float(np.mean([r['visibleSupportMAE'] for r in h])),checkRootMeanPx=float(np.mean([r['rootMeanPx'] for r in h])))
    ar,br=[result['arms'][x] for x in 'AB'];result['gates']=dict(physical=ar['geometry']['pass_'] and br['geometry']['pass_'],sourceSupportGain=br['checkSupportMeanPx']<=.9*ar['checkSupportMeanPx'],rootNonregress=br['checkRootMeanPx']<=ar['checkRootMeanPx']+.5)
    (o/'result.json').write_text(json.dumps(result,indent=2))
    # Registered actual full-head source crop and actual candidate outline/root on same source; actual clay render separate.
    frames=OBS['trainB']+OBS['check'];w=230;h=176;left=145;cols=4;board=Image.new('RGB',(left+cols*w,50+8*h+35),(26,30,39));d=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
    d.text((8,10),'Manju actual source | partial visible ear outline + root marks (no assumed hidden rim)',fill='white',font=bold)
    for j,k in enumerate(frames):
        r,c=divmod(j,cols);src=Image.open(a.source_dir/f'f{k:03d}.png').convert('RGB');o2=O[str(k)];xy=np.asarray(o2['arc']);mid=(xy.min(0)+xy.max(0))/2;box=(int(mid[0]-48),int(mid[1]-42),int(mid[0]+48),int(mid[1]+42))
        def crop(im):return im.crop(box).resize((165,145),Image.Resampling.LANCZOS)
        xx=left+c*w;yy=50+r*4*h
        for row,label in enumerate(['Actual source','A vs B overlays','A actual clay','B actual clay']):
            d.text((8,yy+row*h+75),label,font=font,fill='white')
        d.text((xx+5,yy+2),f'f{k} {M[str(k)][2]:.1f}° '+('fit' if k in OBS['trainB'] else 'check'),font=font,fill='white');board.paste(crop(src),(xx+28,yy+23))
        ov=src.copy();dr=ImageDraw.Draw(ov);dr.line([tuple(p) for p in xy],fill=(245,215,78),width=1)
        for n,col in [('A',(255,74,104)),('B',(53,224,239))]:
            P,F=A[n]['P'],A[n]['I'];q,poly=outline(P,F,k,M);dr.line([tuple(v) for v in np.vstack([poly,poly[0]])],fill=col,width=1)
            for pt in q[[UP,LO]]:dr.ellipse((pt[0]-1.5,pt[1]-1.5,pt[0]+1.5,pt[1]+1.5),fill=col)
        for pt in [o2['upperRoot'],o2['lowerRoot']]:dr.ellipse((pt[0]-1.5,pt[1]-1.5,pt[0]+1.5,pt[1]+1.5),outline=(255,215,78),width=1)
        board.paste(crop(ov),(xx+28,yy+h+23));d.text((xx+5,yy+h+2),'yellow source / red A / cyan B',font=font,fill='white')
        for i,n in enumerate('AB'):
            P,F=A[n]['P'],A[n]['I'];board.paste(crop(clay(P,F,k,M)),(xx+28,yy+(i+2)*h+23))
    board.save(o/'actual-manju-ears.jpg',quality=92)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
