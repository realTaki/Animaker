"""Read-only exact held orientation witness on frozen actual candidate fields; no predictor or threshold change."""
from predict import *
from PIL import Image,ImageDraw,ImageFont
from render_views import Camera,raster,clay
fr=json.loads((ROOT/'results/prediction-freeze.json').read_text());ev=json.loads((ROOT/'results/evaluation.json').read_text());assert ev['predictionFreezeSHA']==sha(ROOT/'results/prediction-freeze.json');pred=np.load(ROOT/'predictions-private/paired-tangent-fields.npz');out={};imgs=[]
for c in fr['cases']:
    n,clip=c['variant'],c['clip'];s=source(n);fidx=np.flatnonzero(mask_source(s,clip));z=next(q for q in c['states']if q['time']==.97);f=s['F'][fidx];rest=s['P'][f];e=rest[:,1:]-rest[:,0:1];rarea=np.linalg.norm(np.cross(e[:,0],e[:,1]),axis=1);M=s['model'];P=M.parts(clip=clip,time=.97)[0].points[s['ii']];pt=P[f];t=pt[:,1:]-pt[:,0:1];n0=norm(np.cross(t[:,0],t[:,1]));ta=np.linalg.norm(np.cross(t[:,0],t[:,1]),axis=1);_,U=np.linalg.qr(e.transpose(0,2,1));iv=np.linalg.inv(U);tc,_=tangent_condition(t,iv);row={};
    for a in 'AB':
        d=pred[z['predictionPrivateKeyPrefix']+'_'+a];na=norm(np.cross(d[:,0],d[:,1]));orient=np.sum(na*n0,axis=1)<=0;cor,_=tangent_condition(d,iv);angs=np.degrees(2*np.arcsin(np.clip(np.linalg.norm(na-n0,axis=1)/2,0,1)));row[a]={'actualOrientationReversalIDs':int(orient.sum()),'actualNativeSourceReversedFacetAreaRatioP50':float(np.median((ta/rarea)[orient]))if orient.any()else None,'actualNativeSourceReversedFacetAreaRatioMinMax':[float(np.min((ta/rarea)[orient])),float(np.max((ta/rarea)[orient]))]if orient.any()else None,'actualNativeTrueSecantConditionRangeIfReversed':[float(tc[orient].min()),float(tc[orient].max())]if orient.any()else None,'predictedDerivativeConditionRangeIfReversed':[float(cor[orient].min()),float(cor[orient].max())]if orient.any()else None,'actualOrientationAngleRangeDegrees':[float(angs[orient].min()),float(angs[orient].max())]if orient.any()else None};
        if a=='B'and orient.any():
            fbad=fidx[orient];ids=np.unique(s['F'][fbad]);ctr=(P[ids].min(0)+P[ids].max(0))/2;span=max(np.ptp(P[ids],axis=0))*2.4;cam=Camera(ctr,max(span,.015),45,0,(330,330));xy=cam(P);hit,bar,dep=raster(xy,s['F'],cam.size,one_sided=False);im=Image.fromarray(clay(P,s['F'],hit,cam));draw=ImageDraw.Draw(im)
            for fid in fbad:
                xx=xy[s['F'][fid],:2];draw.line([tuple(v)for v in np.r_[xx,xx[:1]]],fill='#d33330',width=3)
            imgs.append((n+' '+clip+' .97 actual native pose | '+str(len(fbad))+' B-oriented reversal facets',im))
    out[n+'_'+clip]=row
board=Image.new('RGB',(700,390),'#e8edf0');dr=ImageDraw.Draw(board);ft=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',17);fs=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',13);dr.text((10,8),'Actual native pose: residual B continuous tangent vs planar secant reversals',font=ft,fill='#253c4d')
for j,(name,im)in enumerate(imgs):dr.text((10+j*345,36),name,font=fs,fill='#253c4d');board.paste(im,(10+j*345,57))
board.save(ROOT/'results/actual-residual-orientation-witness.jpg',quality=91);data={'scope':'Post-held read-only same prelocked .97 states, no metrics or candidate change. Marked actual source triangles in original native model; red edge indicator for candidate B orientation mismatch, not proof additional physical native crossing.','sourceCases':out,'actualWitnessBoardSHA':sha(ROOT/'results/actual-residual-orientation-witness.jpg')};dump(ROOT/'results/read-only-orientation-witness.json',data);print(json.dumps(data,indent=2))
