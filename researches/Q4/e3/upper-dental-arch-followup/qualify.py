#!/usr/bin/env python3
"""Private source qualification, no reconstruction or source array output."""
import argparse,hashlib,io,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from inspect_vrm import read_glb,accessor,extract
SHA='36d6d242999d580bd0d3bcd8656bb2d4d5d4839f187d8198226bda905e1d9114'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
NAMES=['cavity','tongue','upper arch','lower arch']
COLORS=[(117,105,104),(190,151,151),(231,228,217),(231,228,217)]
def norm(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-30)
def islands(P,F):
    raw=np.unique(F);Q,W=np.unique(P[raw],axis=0,return_inverse=True);mp=np.full(len(P),-1);mp[raw]=W;I=mp[F]
    parent=list(range(len(Q)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for t in I:
        for a,c in zip(t[:2],t[1:]):parent[root(a)]=root(c)
    L=np.array([root(i) for i in range(len(Q))]);labs=L[I[:,0]]
    keys=sorted(np.unique(labs),key=lambda k:(-np.sum(labs==k),np.flatnonzero(labs==k)[0]))
    comps=[F[labs==k] for k in keys]
    # The two 384T components are identified by the native upper/lower dental controls later, not count.
    return comps

def topology(P,F):
    raw=np.unique(F);Q,W=np.unique(P[raw],axis=0,return_inverse=True);mp=np.full(len(P),-1);mp[raw]=W;I=mp[F]
    e=np.sort(np.concatenate([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]]),axis=1)
    E,C=np.unique(e,axis=0,return_counts=True);ar=np.linalg.norm(np.cross(Q[I[:,1]]-Q[I[:,0]],Q[I[:,2]]-Q[I[:,0]]),axis=1)/2
    bre=E[C==1];adj={}
    for i,j in bre:adj.setdefault(i,[]).append(j);adj.setdefault(j,[]).append(i)
    seen=set();cycles=[]
    for i in adj:
        if i in seen:continue
        todo=[i];seen.add(i);n=0
        while todo:
            j=todo.pop();n+=1
            for k in adj[j]:
                if k not in seen:seen.add(k);todo.append(k)
        cycles.append(n)
    # Source geometric adjacent-facet normal changes, not stored normals.
    fn=norm(np.cross(Q[I[:,1]]-Q[I[:,0]],Q[I[:,2]]-Q[I[:,0]]))
    em={}
    for k,t in enumerate(I):
        for a,b in zip(t,np.roll(t,-1)):em.setdefault(tuple(sorted((a,b))),[]).append(k)
    tr=np.array([np.rad2deg(np.arccos(np.clip(fn[v[0]]@fn[v[1]],-1,1))) for v in em.values() if len(v)==2])
    return dict(rawVertices=len(raw),weldedVertices=len(Q),triangles=len(F),boundaryEdges=len(bre),boundaryComponentVertexCounts=cycles,boundariesCycles=all(len(x)==2 for x in adj.values()),nonmanifoldEdges=int(sum(C>2)),euler=len(Q)-len(E)+len(F),degenerate=int(sum(ar<=1e-18)),boundsSpanMm=(np.ptp(Q,axis=0)*1000).tolist(),surfaceAreaMm2=float(ar.sum()*1e6),adjacentFaceTurnDeg={str(k):float(np.quantile(tr,k)) for k in [0,.5,.95,1]})

def camera(yaw,pitch,center,side,S):
    y,p=np.deg2rad([yaw,pitch])
    v=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)])
    r=np.array([np.cos(y),0,-np.sin(y)]);u=np.cross(v,r)
    return r,u,v,np.array(center),S/side

def render(parts,cam,S=320,mode='clay',texture=None):
    r,u,v,cen,scale=cam;rgb=np.full((S,S,3),[40,46,55],np.uint8);depth=np.full((S,S),-np.inf);owner=np.full((S,S),-1,int)
    for oid,(P,N,F,uv,col) in enumerate(parts):
        A=np.c_[(P-cen)@r*scale+S/2,S/2-(P-cen)@u*scale,(P-cen)@v]
        for ids in F:
            t=A[ids];e=t[1,:2]-t[0,:2];f=t[2,:2]-t[0,:2];den=e[0]*f[1]-e[1]*f[0]
            if den>=-1e-12:continue
            x0=max(0,int(np.floor(t[:,0].min())));x1=min(S-1,int(np.ceil(t[:,0].max())))
            y0=max(0,int(np.floor(t[:,1].min())));y1=min(S-1,int(np.ceil(t[:,1].max())))
            if x1<x0 or y1<y0:continue
            yy,xx=np.mgrid[y0:y1+1,x0:x1+1];dx=xx+.5-t[0,0];dy=yy+.5-t[0,1]
            w1=(dx*f[1]-dy*f[0])/den;w2=(e[0]*dy-e[1]*dx)/den;w0=1-w1-w2;w=np.stack((w0,w1,w2),axis=-1)
            Z=w@t[:,2];zz=depth[y0:y1+1,x0:x1+1];hit=(w.min(-1)>=-1e-9)&(Z>zz)
            if not hit.any():continue
            if mode=='source-color':
                q=w@uv[ids];H,W=texture.shape[:2];px=q[...,0]*W-.5;py=q[...,1]*H-.5
                a=np.floor(px).astype(int);b=np.floor(py).astype(int);s=px-a;t2=py-b
                a1=(a+1)%W;b1=(b+1)%H;a%=W;b%=H
                C=((1-s)[...,None]*(1-t2)[...,None]*texture[b,a]+s[...,None]*(1-t2)[...,None]*texture[b,a1]+(1-s)[...,None]*t2[...,None]*texture[b1,a]+s[...,None]*t2[...,None]*texture[b1,a1])
                hit&=C[...,3]>=127.5;C=np.round(C[...,:3]).astype(np.uint8)
            else:
                # Actual triangle geometric normal, or authored interpolated normal for smooth clay.
                fn=norm(np.cross(P[ids[1]]-P[ids[0]],P[ids[2]]-P[ids[0]]))
                nn=norm(w@N[ids]) if mode in ('clay','wire') else fn
                L=norm(.26*r+.5*u+v);shade=.39+.61*np.clip(nn@L,0,1)
                C=np.broadcast_to(np.round(np.asarray(col)*np.asarray(shade)[...,None]).astype(np.uint8),(*Z.shape,3)).copy()
                if mode=='wire':
                    alt=np.array([abs(den)/max(np.linalg.norm(A[ids[(j+1)%3],:2]-A[ids[(j+2)%3],:2]),1e-10) for j in range(3)])
                    C[(w*alt).min(-1)<.55]=[36,42,50]
            rgb[y0:y1+1,x0:x1+1][hit]=C[hit];zz[hit]=Z[hit];owner[y0:y1+1,x0:x1+1][hit]=oid
    return Image.fromarray(rgb),depth,owner

def get_image(g,b,index):
    i=g['images'][g['textures'][index]['source']]['bufferView'];v=g['bufferViews'][i];o=v.get('byteOffset',0)
    return np.array(Image.open(io.BytesIO(b[o:o+v['byteLength']])).convert('RGBA'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert sha(a.source)==SHA
    a.out.mkdir(exist_ok=True,parents=True)
    g,b=read_glb(a.source);meta=g['extensions']['VRM']['meta'];assert meta['title']=='PS_Female' and meta['licenseName']=='Redistribution_Prohibited'
    node=g['nodes'][0];me=g['meshes'][node['mesh']];pr=me['primitives'][0];names=me['extras']['targetNames'];assert not any(node.get('weights',me.get('weights',[])))
    P=accessor(g,b,pr['attributes']['POSITION']).astype(float);N=accessor(g,b,pr['attributes']['NORMAL']).astype(float);F=accessor(g,b,pr['indices']).reshape(-1,3).astype(int);uv=accessor(g,b,pr['attributes']['TEXCOORD_0']).astype(float)
    P[:,[0,2]]*=-1;N[:,[0,2]]*=-1
    FC=islands(P,F);assert sorted(map(len,FC))==[384,384,448,480]
    morphs=['jawOpen','jawForward','jawLeft','tongueOut','Fcl_HA_Hide','Fcl_HA_Fung1_Up','Fcl_HA_Fung1_Low','Fcl_HA_Fung2_Up','Fcl_HA_Fung2_Low','Fcl_HA_Fung3_Up','Fcl_HA_Fung3_Low','Fcl_HA_Short_Up','Fcl_HA_Short_Low']
    D={};DN={}
    for k in morphs:
        t=pr['targets'][names.index(k)];d=accessor(g,b,t['POSITION']).astype(float);n=accessor(g,b,t['NORMAL']).astype(float)
        d[:,[0,2]]*=-1;n[:,[0,2]]*=-1;D[k]=d;DN[k]=n
    # Determine semantic identities using actual selective deformation.
    FC=sorted(FC,key=lambda f: -len(f))
    if np.max(np.linalg.norm(D['Fcl_HA_Fung1_Up'][np.unique(FC[2])],axis=1))<1e-6:FC[2],FC[3]=FC[3],FC[2]
    assert all(np.max(np.linalg.norm(D[k][np.unique(FC[j])],axis=1))>1e-3 for j,k in [(1,'tongueOut'),(2,'Fcl_HA_Fung1_Up'),(3,'Fcl_HA_Fung1_Low')])
    for j,k in [(1,'tongueOut'),(2,'Fcl_HA_Fung1_Up'),(3,'Fcl_HA_Fung1_Low')]:
        assert all(np.max(np.linalg.norm(D[k][np.unique(FC[q])],axis=1))<1e-9 for q in range(4) if q!=j)
    _,rr=extract(a.source)
    receipt={'source':{'sha256':SHA,'bytes':a.source.stat().st_size,'commit':'756f5abab7d2295ad5b5dbc2cd86972c388c48d2','file':'VRoid_V110_Female_v1.1.3.vrm','author':meta['author'],'title':meta['title'],'embeddedLicense':meta['licenseName'],'neutralFaceSkinDifferenceMaxM':max(x['skinDeltaMaxM'] for x in rr['meshPrimitives'] if x['node']=='Face'),'authorUsage':'author README permits private research; acknowledges applicable third-party rights. VRoid source treated private, no source mesh/texture redistribution.'},
    'method':'Actual rest source morph geometry, native +1 shape deltas, all positions in metres, proper 180° Y rotation (source faces -Z). Exact positional weld per connected island at neutral; zero source fitting or geometry transfer. Orthographic camera pixel center, backface culling, geometric flat normals or authored smooth normals; source-color view actual decoded base-color sampled bilinear with alpha mask, no invented tooth separators. Native unlit material, no normal texture contributes to source-color render. Diagnostic component isolation removes occlusion, not a real externally visible mouth view.',
    'components':{}}
    for name,f in zip(NAMES,FC):
        idx=np.unique(f);q=topology(P,f);q['morphs']={}
        for k in morphs:
            d=D[k][idx];mag=np.linalg.norm(d,axis=1);q['morphs'][k]={'movedGt0p01Mm':int(sum(mag>1e-5)),'maxMm':float(mag.max()*1000),'meanXYZMm':(d.mean(0)*1000).tolist()}
        receipt['components'][name]=q
    tex=get_image(g,b,g['materials'][0]['pbrMetallicRoughness']['baseColorTexture']['index'])
    S=320;root=Path('/usr/share/fonts/truetype/liberation')
    font=ImageFont.truetype(str(root/'LiberationSans-Regular.ttf'),17);big=ImageFont.truetype(str(root/'LiberationSans-Regular.ttf'),24)
    # All same scale and calibrated center for a component across its matching modes/angles.
    board=Image.new('RGB',(5*S,4*(S+48)+55),(27,32,40));draw=ImageDraw.Draw(board)
    draw.text((12,12),'PS Female native oral islands | independent physical geometry, no source fitting',font=big,fill='white')
    for j,(name,f,col) in enumerate(zip(NAMES,FC,COLORS)):
        q=P[np.unique(f)];cen=(q.min(0)+q.max(0))/2
        elev=-90 if j==2 else 90
        views=[(0,0,'source-color','Front / native base color'),(0,0,'flat','Front / geometric clay'),(45,0,'clay','45° / smooth clay'),(90,0,'clay','90° / smooth clay'),(0,elev,'wire','Occlusal / wire')]
        y=55+j*(S+48)
        draw.text((8,y),f'{name} | {len(f)} triangles | neutral native source',font=font,fill='white')
        for k,(yaw,pitch,mode,label) in enumerate(views):
            im,z,o=render([(P,N,f,uv,col)],camera(yaw,pitch,cen,.056,S),S,mode,tex)
            board.paste(im,(k*S,y+46))
            draw.text((k*S+8,y+24),label,font=font,fill=(221,228,236))
    board.save(a.out/'private-oral-islands.jpg',quality=92)
    # A real native morph readback for all four parts together and selective dental changes.
    board=Image.new('RGB',(5*S,4*(S+48)+60),(27,32,40));draw=ImageDraw.Draw(board)
    draw.text((12,12),'Native deformations | mouth modules in shared object space | source only',font=big,fill='white')
    q=P[np.unique(F)];cen=(q.min(0)+q.max(0))/2;cen[1]-=.006
    states=[('neutral',{}),('jawOpen +1',{'jawOpen':1}),('jawOpen + tongueOut',{'jawOpen':1,'tongueOut':1}),('Fung1 Up/Low +1 (isolated arches)',{'Fcl_HA_Fung1_Up':1,'Fcl_HA_Fung1_Low':1})]
    for j,(label,weights) in enumerate(states):
        pp=P+sum([D[k]*v for k,v in weights.items()],np.zeros_like(P));nn=norm(N+sum([DN[k]*v for k,v in weights.items()],np.zeros_like(N)))
        subset=[2,3] if j==3 else range(4)
        parts=[(pp,nn,FC[k],uv,COLORS[k]) for k in subset]
        y=60+j*(S+48);draw.text((8,y),label,font=font,fill='white')
        for k,(yaw,pitch,mode,lab) in enumerate([(0,0,'source-color','Front / base color'),(0,0,'clay','Front / clay'),(45,0,'clay','45° / clay'),(90,0,'clay','90° / clay'),(0,30,'wire','30° above / wire')]):
            im,z,o=render(parts,camera(yaw,pitch,cen,.072,S),S,mode,tex);board.paste(im,(k*S,y+46));draw.text((k*S+8,y+24),lab,font=font,fill='white')
    board.save(a.out/'private-native-morphs.jpg',quality=92)
    # Actual skin context showing whether the oral components are naturally observed at jaw opening.
    fullP=P.copy();fullN=N.copy();fullF=np.concatenate([accessor(g,b,pr['indices']).reshape(-1,3) for pr in me['primitives'] if '_SKIN' in g['materials'][pr['material']]['name']])
    assert all(np.array_equal(accessor(g,b,k['attributes']['POSITION']),accessor(g,b,me['primitives'][0]['attributes']['POSITION'])) for k in me['primitives'])
    board=Image.new('RGB',(3*S,3*(S+48)+60),(27,32,40));draw=ImageDraw.Draw(board)
    draw.text((10,10),'Actual native face context | skin + oral modules | clay',font=big,fill='white')
    for j,(label,weight) in enumerate([('Neutral',0),('jawOpen +0.5',.5),('jawOpen +1',1)]):
        pp=P+D['jawOpen']*weight;nn=norm(N+DN['jawOpen']*weight);parts=[(pp,nn,fullF,uv,(218,204,189))]+[(pp,nn,f,uv,c) for f,c in zip(FC,COLORS)]
        y=60+j*(S+48);draw.text((8,y),label,font=font,fill='white')
        for k,(yaw,pitch) in enumerate([(0,0),(45,0),(90,0)]):
            im,z,o=render(parts,camera(yaw,pitch,cen,.09,S),S,'clay',tex);board.paste(im,(k*S,y+46));draw.text((k*S+8,y+24),f'{yaw}°',font=font,fill='white')
    board.save(a.out/'private-native-context.jpg',quality=92)
    receipt['calibration']={'meshCoordinates':'metres in raw authored rest and native position/normal deltas; rigid Y180','islandSquarePixels':S,'islandOrthoWidthMm':56,'nativeMorphSquareWidthMm':72,'contextSquareWidthMm':90,'viewYawDeg':[0,45,90],'occlusalPitchDeg':{'upper arch':-90,'lower arch':90,'tongue':90,'cavity':90},'morphContextWeights':[0,.5,1],'privateBoardsSha256':{p.name:sha(p) for p in a.out.glob('*.jpg')}}
    (a.out/'qualification-aggregate.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print('source and private figures',sha(a.out/'qualification-aggregate.json'),receipt['calibration']['privateBoardsSha256'])

if __name__=='__main__':main()
