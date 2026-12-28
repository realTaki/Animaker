"""Render original private game geometry, matte diagnostic RGB only; no source texture/mesh output.
Run with --fischl-geometry and --lumine-geometry pointing to authorized original source arrays.
"""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
W,H=768,1152
BG=np.array([231,229,224],np.float32)
YAW=(0,45,90,180,-90,-45)
def setup(path,model):
    D=load(path);out=[]
    pal={'Face':[232,205,177],'Face_Eye':[232,205,177],'Brow':[52,48,45],'EyeStar':[250,252,250]}
    for d in D:
        P=np.array(d.get('P',d.get('vertices')),float);I=np.array(d.get('I',d.get('triangles')),int)
        N=np.array(d.get('N',d.get('sourceCornerNormals')),float)
        if N.shape==(len(I),9):N=N.reshape(-1,3,3)
        M=np.array(d.get('mat',d.get('triMaterial')),int)
        assert P.ndim==2 and P.shape[-1]==3 and I.shape[-1]==3 and N.shape==(len(I),3,3) and len(M)==len(I)
        if d['name']=='Body':
            palette=np.array([[193,181,151],[161,174,188],[119,137,161]],float) if model=='Lumine' else np.array([[87,76,111],[174,165,184],[127,109,146]],float)
            C=palette[M]
            # Authored Body material groups are mixed (hair/trim/iris etc.); matte
            # color is only an ordinary diagnostic aid, never semantic inference input.
        else: C=np.repeat(np.array(pal.get(d['name'],[195,195,195]))[None],len(I),axis=0)
        out.append((d['name'],P,I,N,M,C))
    p=np.concatenate([d[1] for d in out])
    lo,hi=p.min(0),p.max(0);target=(lo+hi)/2;scale=H*.90/(hi[2]-lo[2])
    assert np.isfinite(scale) and scale>0
    return out,target,float(scale)
def render(parts,target,scale,yaw):
    a=math.radians(yaw);near=np.array([math.sin(a),-math.cos(a),0]);right=np.array([math.cos(a),math.sin(a),0]);up=np.array([0,0,1]);R=np.stack([right,up,near]);light=np.array([-.40,.72,.75])@R;light/=np.linalg.norm(light)
    canvas=np.zeros((H,W,3),np.float32)+BG;zbuf=np.full((H,W),-np.inf,np.float32)
    for name,P,I,N,M,C in parts:
        q=(P-target)@R.T;pr=np.c_[q[:,0]*scale+W/2,H/2-q[:,1]*scale,q[:,2]]
        T=P[I];fn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);front=fn@near>0
        # Actual hair cards may be two-sided. Preserve original triangles;
        # both sides of original Body hair/dress group are ordinary matte rendered.
        double=(name=='Body')&(np.isin(M,[0,2]));vis=front|double
        shade=.56+.44*np.clip(N@light,0,1)
        for k in np.flatnonzero(vis):
            A,B,Cc=pr[I[k]]
            x0=max(0,int(math.floor(min(A[0],B[0],Cc[0]))));x1=min(W-1,int(math.ceil(max(A[0],B[0],Cc[0]))))
            y0=max(0,int(math.floor(min(A[1],B[1],Cc[1]))));y1=min(H-1,int(math.ceil(max(A[1],B[1],Cc[1]))))
            if x0>x1 or y0>y1:continue
            dn=(B[1]-Cc[1])*(A[0]-Cc[0])+(Cc[0]-B[0])*(A[1]-Cc[1])
            if abs(dn)<1e-10:continue
            xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
            f=((B[1]-Cc[1])*(xx-Cc[0])+(Cc[0]-B[0])*(yy-Cc[1]))/dn;g=((Cc[1]-A[1])*(xx-Cc[0])+(A[0]-Cc[0])*(yy-Cc[1]))/dn;h=1-f-g
            d=f*A[2]+g*B[2]+h*Cc[2];z=zbuf[y0:y1+1,x0:x1+1];hit=(f>=-1e-8)&(g>=-1e-8)&(h>=-1e-8)&(d>z)
            if not hit.any():continue
            z[hit]=d[hit]
            s=f*shade[k,0]+g*shade[k,1]+h*shade[k,2]
            canvas[y0:y1+1,x0:x1+1][hit]=s[hit,None]*C[k]
    im=Image.fromarray(canvas.clip(0,255).astype(np.uint8))
    return im,{'yaw_degrees':yaw,'elevation_degrees':0,'orthographic_target':target.tolist(),'R':R.tolist(),'scale_px_per_m':scale,'width':W,'height':H,'foreground_pixels':int(np.isfinite(zbuf).sum())}
def main():
    p=argparse.ArgumentParser();p.add_argument('--fischl-geometry',required=True);p.add_argument('--lumine-geometry',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True);receipt=[];t=time.perf_counter()
    for model,path,source,expected in [('Fischl',a.fischl_geometry,'10000031','0cc731c0ebd4e849f14cef75d3d6e0d5179d46f6ea9183aaeda71dcd7c8df462'),('Lumine',a.lumine_geometry,'10000007','6f581a11e189239ff68a89d7f05bc49cb6e0e4dfb4424441574de4494e9f398b')]:
        assert sha(path)==expected,(model,sha(path),expected)
        path=Path(path);part,target,scale=setup(path,model);d=out/model;d.mkdir(exist_ok=True);r={'model':model,'id':source,'input_geometry_sha256':expected,'V':sum(len(x[1])for x in part),'T':sum(len(x[2])for x in part),'camera_roster':[]}
        b=Image.new('RGB',(3*210,2*350+35),(36,39,45));dr=ImageDraw.Draw(b);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15);dr.text((8,8),f'Actual {model} | fixed true geometry | matte RGB',font=font,fill='white')
        for i,y in enumerate(YAW):
            im,meta=render(part,target,scale,y);p=d/f'v{i:02d}.png';im.save(p);meta.update(file=p.name,sha256=sha(p),anchor=i in [0,2]);r['camera_roster'].append(meta)
            x=(i%3)*210;ys=35+(i//3)*350;dr.text((x+5,ys+4),f'{y:+} deg',font=font,fill='white');im.thumbnail((205,325));b.paste(im,(x+(210-im.width)//2,ys+22));print(model,y,meta['foreground_pixels'],flush=True)
        b.save(d/'contact.jpg',quality=92);receipt.append(r)
    o={'method':'original fixed source mesh, original authored corner normals, independent matte color per original material slot, no raw source output; Body hair/dress slots two-sided','source_permission':'private existing authorized source geometry for technical render-only research','models':receipt,'elapsed_seconds':time.perf_counter()-t}
    p=out/'receipt.json';p.write_text(json.dumps(o,indent=2,allow_nan=False));print('receipt',sha(p),'seconds',o['elapsed_seconds'])
if __name__=='__main__':main()
