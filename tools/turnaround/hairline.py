"""Trace numeric hair–skin boundaries (not the hair colour), inside an authored
face ROI. Thin inner-eye and lip lines cannot be mistaken for the hairline:
the cool connected pigment must join the crown. Scale is uniform crown→chin.
Use a manual trace for artworks whose hair is warm or where skin is occluded.
"""
import sys,numpy as np,json
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from pathlib import Path
from report import crop,load,panel,Image
def trace(im,span):
 a=np.asarray(im).astype(float);r,g,b=a.transpose(2,0,1);Y,X=np.indices(r.shape)
 dark=(b>r+3)&(r<145)&(g<153);ll,_=nd.label(dark);sz=np.bincount(ll.ravel());sz[0]=0;hair=nd.binary_closing(ll==sz.argmax(),iterations=1)
 skin=nd.binary_closing((r>173)&(r>g+10)&(g>b+1),iterations=1);body=nd.binary_fill_holes(skin);dy,dx=np.gradient(nd.gaussian_filter(body.astype(float),2.1))
 skinEdge=body&~nd.binary_erosion(body)&nd.binary_dilation(hair,iterations=3)
 y,x=np.where(skinEdge&(X>=span[0])&(X<=span[1])&(Y>=113)&(Y<=275))
 f=np.stack((x,y),1);norm=np.stack((dx[y,x],dy[y,x]),1);N=np.linalg.norm(norm,axis=1);ok=N>.035;f=f[ok];norm=norm[ok]/N[ok,None]
 # Quantize sample density, not the landmark locations.
 _,take=np.unique(np.floor(f/3).astype(int),axis=0,return_index=True)
 return [[int(xx),int(yy),round(float(nx),3),round(float(ny),3)] for (xx,yy),(nx,ny) in zip(f[take],norm[take])]
if __name__=='__main__':
 cfg=load(sys.argv[1]);A=load(sys.argv[2]);R=load(str(sys.argv[4])+'.json');ref=Image.open(sys.argv[3]);data={}
 for n in cfg['fitYaw']:
  k=str(cfg['cameraYaw'][str(n)]);span=cfg['hairBoundaryX'][str(n)]
  r=trace(crop(Image.open(Path(sys.argv[4])/f'{k}.png'),R[k]),span);t=trace(crop(panel(ref,n),A[str(n)]),span)
  data[k]=dict(source=r,target=t,crown=R[k]['crown'],chin=R[k]['chin'])
 Path(sys.argv[5]).write_text(json.dumps(data,separators=(',',':'))+'\n')
