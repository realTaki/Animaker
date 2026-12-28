"""Re-render the three original ordinary matte source screenshots, outside repo."""
import argparse,hashlib,math
from pathlib import Path
import numpy as np
from PIL import Image
EXPECTED=['d4410baceba087c483a6cd783202681396260b20bccc64143d555955827c35b5','bdafdced55dfc7a44d537f8d092852a7bc218812713bc222fa9ca08b54cecd4a','6b8b0cac31fb05a5a946c6b8a01c6a57fb008e21a5ffe908bb21ff414ad31cf4']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def render(q,yaw):
    a=np.radians(yaw); near=np.array([np.sin(a),-np.cos(a),0.]); right=np.array([np.cos(a),np.sin(a),0.]);up=np.cross(near,right);R=np.stack([right,up,near]); W=640
    target=q['target'];s=float(q['scale']);light=np.asarray([-.36,.75,.78])@R;light/=np.linalg.norm(light);colors=[[230,227,219],[230,227,219],[93,88,77],[158,154,143],[158,154,143],[230,227,219]]
    canvas=np.zeros((W,W,3),np.float32)+np.array([41,44,51]);zbuf=np.full((W,W),-np.inf)
    for j,color in enumerate(colors):
        e0,e1=q['triangle_offsets'][j:j+2];v0,v1=q['vertex_offsets'][j:j+2]
        P=q['P'][v0:v1];I=q['I'][e0:e1]-v0;N=q['N'][e0:e1]
        q0=(P-target)@R.T; qq=np.c_[q0[:,0]*s+W/2,W/2-q0[:,1]*s,q0[:,2]]
        Ts=qq[I];orig=P[I];fn=np.cross(orig[:,1]-orig[:,0],orig[:,2]-orig[:,0]);visible=fn@near>0.;c=.48+.52*np.clip(N@light,0,1);base=np.asarray(color)
        for k,(A,B,C) in enumerate(Ts):
            if not visible[k]:continue
            x0=max(0,int(math.floor(min(A[0],B[0],C[0]))));x1=min(W-1,int(math.ceil(max(A[0],B[0],C[0]))));y0=max(0,int(math.floor(min(A[1],B[1],C[1]))));y1=min(W-1,int(math.ceil(max(A[1],B[1],C[1]))))
            if x0>x1 or y0>y1:continue
            den=(B[1]-C[1])*(A[0]-C[0])+(C[0]-B[0])*(A[1]-C[1])
            if abs(den)<1e-9:continue
            xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
            u=((B[1]-C[1])*(xx-C[0])+(C[0]-B[0])*(yy-C[1]))/den;v=((C[1]-A[1])*(xx-C[0])+(A[0]-C[0])*(yy-C[1]))/den;w=1-u-v
            z=u*A[2]+v*B[2]+w*C[2];region=zbuf[y0:y1+1,x0:x1+1];hit=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(z>region)
            if not hit.any():continue
            region[hit]=z[hit];brightness=u*c[k,0]+v*c[k,1]+w*c[k,2];canvas[y0:y1+1,x0:x1+1][hit]=brightness[hit,None]*base
    return Image.fromarray(canvas.clip(0,255).astype(np.uint8))
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert sha(a.source)=='e3e750f228bedfb8e1bbde460fa3cd13a10ab8801cfc215329dacab875b784e6';q=np.load(a.source);a.output.mkdir(parents=True,exist_ok=False)
    for yaw,want in zip([0,45,-45],EXPECTED):
        path=a.output/f'front-source-{yaw:+03d}.png';render(q,yaw).save(path)
        got=sha(path);print(yaw,got);assert got==want
if __name__=='__main__':main()
