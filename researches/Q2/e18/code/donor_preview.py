from donor_probe import *
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,os.environ['ANIMAKE_QA_DIR'])
from render_views import Camera,raster,clay,visible_edges,part_colours
def ftri(F):return np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
def selecttri(g,c):return ftri([g['F'][i]for i in c['rawFaceIndices']])
def render(P,T,cam,wire=False,label=None,normals=None):
 xyz=cam(P);hit,bar,depth=raster(xyz,T,cam.size,one_sided=False);a=clay(P,T,hit,cam)
 if normals is not None:
  ok=hit>=0; n=(normals[hit[ok]]*bar[ok][:,:,None]).sum(1)@cam.axes.T;n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12);n=np.where(n[:,2:]<0,-n,n)
  l=np.array([-.45,.55,.7]);l/=np.linalg.norm(l);shade=.3+.7*np.clip(n@l,0,1);a[ok]=(shade[:,None]*np.array([226,220,214])).astype(np.uint8)
 if label is not None:
  shade=a[:,:,0]/226;mask=hit>=0;col=part_colours(int(max(label))+1);a[mask]=(col[label[hit[mask]]]*shade[mask,None]).astype(np.uint8)
 if wire:
  e=visible_edges(xyz,T,depth,cam.span*.0009);a[e]=[67,85,102]
 return Image.fromarray(a)
def detail(P,T,cam,extra_edges=None):
 im=render(P,T,cam,True)
 if extra_edges is not None:
  dr=ImageDraw.Draw(im);xy=cam(P)
  for a,b in extra_edges:dr.line([tuple(xy[a,:2]),tuple(xy[b,:2])],fill='#e25239',width=2)
 return im
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
title=ImageFont.truetype(font,24);lab=ImageFont.truetype(font,15);sub=ImageFont.truetype(font,18)
patch,_=patch_assets()
im=Image.new('RGB',(1540,1108),'#f5f3ee');d=ImageDraw.Draw(im)
d.text((15,5),'CC0 donor heads • actual source geometry, no hair or texture shader',font=title,fill='#203952')
d.text((15,35),'Both rows same normalized physical head framing, orthographic +Z front. Main skin = largest raw connected component.',font=lab,fill='#36576d')
size=(300,246);cols=[15,265,515,765,1015,1265]
for i,(name,raw,blink,mouth) in enumerate([('Akane 1.1',patch['PC_akane.fbx'],'EYE_close','A'),('Sick 1.1',raw_zip('Sick_v1.1.zip','Sick.fbx'),'vrc_blink','jawOpen')]):
 g=mesh_data(raw)['Body'];P=g['P'];F=g['F'];T=g['T'];C=components(P,F);S=selecttri(g,C[0]);Q=P[C[0]['rawVIndices']];lo=Q.min(0);hi=Q.max(0);target=(lo+hi)/2;span=(hi[1]-lo[1])*1.13
 y=66+i*505
 d.text((15,y),f"{name}  •  {len(T):,} T total head mesh | {len(S):,} T continuous main shell | {len(C)} connected parts",font=sub,fill='#233e56')
 labels=['Skin front / native normals','Skin profile / native normals','Main shell wire / 45°','All head geometry / 45°','Native blink (skin wire)','Native mouth open (skin wire)']
 for x,L in zip(cols,labels):d.text((x,y+28),L,font=lab,fill='#415466')
 for j,(points,tri,yaw,wire)in enumerate([(P,S,0,False),(P,S,90,False),(P,S,45,True),(P,T,45,False),(P+g['shapes'][blink],S,0,True),(P+g['shapes'][mouth],S,0,True)]):
  cam=Camera(target,span,yaw,0,size)
  tri_map=np.repeat(np.arange(len(F)),[len(q)-2 for q in F]);ns=g['TN'][np.isin(tri_map,C[0]['rawFaceIndices'])] if j in (0,1) else g['TN'] if j==3 else None
  a=render(points,tri,cam,wire,normals=ns);im.paste(a,(cols[j],y+52))
 # skin wire front cropped; show mouth/eye recess in main shell without overlays and ear as isolated component
 d.text((15,y+359),'Front wire',font=lab,fill='#3d5365')
 dl=render(P,S,Camera(target,span,0,0,(115,121)),True);im.paste(dl,(15,y+378))
 # Actual boundary loops highlight in rear 135°
 E=collections.Counter(tuple(sorted((int(a),int(b))))for k in C[0]['rawFaceIndices']for f in [F[k]]for a,b in zip(f,np.roll(f,-1)))
 bd=[k for k,v in E.items()if v==1]
 d.text((158,y+359),'Rear boundary',font=lab,fill='#3d5365')
 dl=detail(P,S,Camera(target,span,145,0,(115,140)),bd);im.paste(dl,(158,y+378))
 # isolated actual ear: two symmetric components by center extreme near side, select positive.
 ear=next(c for c in C[1:] if c['mid'][0]>.06 and c['tri']>300);E=selecttri(g,ear);Qe=P[ear['rawVIndices']];qe=(Qe.max(0)+Qe.min(0))/2;sp=max(np.ptp(Qe,axis=0))*1.25
 d.text((320,y+359),'Ear wire',font=lab,fill='#3d5365')
 im.paste(render(P,E,Camera(qe,sp,45,0,(115,125)),True),(320,y+378))
 print(name,'ear',ear['tri'])
 d.text((480,y+372),f"Main shell: {C[0]['rawV']:,} V / {C[0]['boundaryEdges']} open edges; {len(C[0]['loops'])} loops. UV-atlas cards and buried alternatives not isolated in full-head tile.",font=lab,fill='#324f66')
 d.text((480,y+399),'Blink and mouth tiles use actual native blendshape delta at 100%, only skin; not runtime animation or transplant.',font=lab,fill='#324f66')
d.text((15,1082),'Native corner-normal clay on first two + fourth tiles; other tiles geometric flat shading and true wires. Source topology only; no fit or alteration.',font=lab,fill='#3d5165')
im.save(D/'private'/'donor-actual-head-board.jpg',quality=92,optimize=True)
