"""Held true native author directions decoded exactly once after frozen diagnostic arm hashes."""
from source import *
from posed_glb import PosedGLB
from render_views import Camera,raster
from strict_crossing_gate import exact
from PIL import Image,ImageDraw,ImageFont
import time
T0=time.perf_counter();fr=json.loads((ROOT/'results/candidate-freeze.json').read_text());assert fr['protocolSHA']==sha(ROOT/'protocol.md')and fr['sourceNeutralQualificationSHA']==sha(ROOT/'neutral-qualification.json');ab={x:ROOT/f'candidate-private/{x}-native-normal.glb'for x in 'AB'};assert all(sha(y)==fr['arms'][x]['sha256']for x,y in ab.items());assert fr['supportOnlySHA']==sha(ROOT/'candidate-private/source-support-only.npz');raw=raw_source();P,F,N0,UV,ids,dp,c=topology(raw);assert fr['sourceP_SHA']==hasharr(P)and fr['sourceI_SHA']==hasharr(F)and fr['sourceCornerN0SHA']==hasharr(N0)and fr['sourceCornerUVSHA']==hasharr(UV);sup=np.load(ROOT/'candidate-private/source-support-only.npz');models={n:PosedGLB(p)for n,p in ab.items()};
# First access to selected author sparse directional field in this experiment AFTER actual candidate freeze.
fields,info=shape_normal_deltas(raw,KEYS);sourceDN={k:fields[k][ids][F]for k in KEYS};elig={};sourceactive={}
for k in KEYS:
    d=sourceDN[k];active=np.linalg.norm(d,axis=-1)>1e-8;sourceactive[k]=active;r=np.linalg.norm(N0+d,axis=-1);a=np.abs(r[active]-1);rec={'actualStoredSourceNormalHash':hasharr(fields[k]),'mainCornerExactDirectionalSourceHash':hasharr(d),'activeNativeAuthorNormalCorners':int(active.sum()),'activeNativeAuthorNormalV':int(np.sum(np.linalg.norm(fields[k][ids],axis=-1)>1e-8)),'nonzeroNativeEndpointMinimumNorm':float(r.min()),'endpointAdditiveLengthErrorP95':float(np.percentile(a,95))if active.any()else None,'endpointAdditiveLengthErrorMax':float(a.max())if active.any()else None,'actualAuthorActiveCornerOutsideSourceGeometryOneRing':int(np.sum(active&~np.isin(F,sup[k]))),'metadata':info[k]};rec['qualified']=rec['activeNativeAuthorNormalCorners']>=20 and rec['nonzeroNativeEndpointMinimumNorm']>1e-12 and rec['endpointAdditiveLengthErrorP95']<=.15 and rec['endpointAdditiveLengthErrorMax']<=.5;elig[k]=rec
Q=[k for k,x in elig.items()if x['qualified']];dump(ROOT/'truth-private/actual-author-direction-lock-and-qualification.json',elig);print('actual source normal field eligibility:',json.dumps(elig,indent=2),flush=True)
if len(Q)<2:
    out={'protocolSHA':fr['protocolSHA'],'candidateFreezeSHA':sha(ROOT/'results/candidate-freeze.json'),'actualSourceNormalQualificationSHA':sha(ROOT/'truth-private/actual-author-direction-lock-and-qualification.json'),'sourceEligibility':elig,'qualifiedSourceCaseCount':len(Q),'requestedCaseCount':len(KEYS),'minimumQualifiedToInterpret':2,'sourceQualificationFailure':True,'methodEvaluationExecuted':False,'actualSec':time.perf_counter()-T0};dump(ROOT/'results/evaluation.json',out);print('SOURCE QUALIFICATION STOP; no held score/render',flush=True);raise SystemExit(0)
# Source qualification passed. Native actual per-corner readback exact and identity of actual source input geometry.
start_raw=P[F].reshape(-1,3).astype('<f4');Nraw=N0.reshape(-1,3).astype('<f4');Uraw=UV.reshape(-1,2).astype('<f4');ROI=[];A0={};AD={}
for arm,mo in models.items():
    p=mo.doc['meshes'][0]['primitives'][0];a=p['attributes'];assert np.array_equal(mo.array(a['POSITION']),start_raw)and np.array_equal(mo.array(a['NORMAL']),Nraw)and np.array_equal(mo.array(a['TEXCOORD_0']),Uraw)and np.array_equal(mo.array(a['_SOURCE_VERTEX_ID']).ravel(),ids[F].ravel())and np.array_equal(mo.array(p['indices']),np.arange(F.size,dtype='<u2'));AD[arm]={}
    for j,k in enumerate(KEYS):
        assert np.array_equal(mo.array(p['targets'][j]['POSITION']),dp[k][F].reshape(-1,3).astype('<f4'));AD[arm][k]=np.asarray(mo.array(p['targets'][j]['NORMAL']),float).reshape(F.shape+(3,))
# An actual source truth normal field is N0 + stored sparse per-original vertex delta, normalized.
weights=np.repeat(np.linalg.norm(geometric_normals(P,F)[2],axis=1)[:,None],3,axis=1)/6;idx=F.reshape(-1);groups=[np.where(idx==j)[0]for j in range(len(P))]
def angular(a,b):return np.degrees(2*np.arcsin(np.clip(np.linalg.norm(a-b,axis=-1)/2,0,1)))
def metric(a,b,mask):
    x=angular(a,b)[mask];w=weights[mask];return {'corners':len(x),'weightedRMSDegrees':float(np.sqrt(np.sum(w*x*x)/w.sum())),'unweightedP95Degrees':float(np.percentile(x,95)),'maxDegrees':float(x.max())}
def seams(a):
    a=a.reshape(-1,3);z=[]
    for g in groups:
        q=a[g];z.append(np.max(angular(q[:,None],q[None,:])))
    return np.asarray(z)
center=(P.min(0)+P.max(0))/2;span=float(np.ptp(P,axis=0).max()*1.14);YAW=(0,45,-45,75,-75);CAMS={y:Camera(center,span,y,0,(384,384))for y in YAW};LIGHTS=[unit(np.asarray(x,float))for x in ((.4,.6,1.),(-.6,.3,1.),(.2,.9,-.4))]
def shades(hit,bar,N):
    m=hit>=0;nu=unit(np.einsum('ni,nij->nj',bar[m],N[hit[m]]));return np.asarray([.22+.78*np.maximum(nu@L,0)for L in LIGHTS]),m

def img(v,mask):
    im=np.full(mask.shape+(3,),[240,243,246],np.uint8);im[mask]=(np.clip(v[:,None],0,1)*np.array([231,222,216])).astype('u1');return im
rows=[];files={};boards=[];phys=[];orig_p=PosedGLB(ab['A']);raw0=np.asarray(Nraw,float).reshape(F.shape+(3,));
for k in Q:
    lo=np.isin(F,sup[k]);aa=sourceactive[k]
    for w in (.25,.5,.75,1.):
        geo=P+w*dp[k];src=unit(N0+w*sourceDN[k]);directions={'truth':src,'A':unit(raw0+w*AD['A'][k]),'B':unit(raw0+w*AD['B'][k]),'static':N0};
        for arm,mo in models.items():
            posed=np.asarray(mo.parts(morphs={k:w})[0].points,float).reshape(F.shape+(3,));assert np.array_equal(posed,geo[F]);assert max(np.max(abs(np.linalg.norm(directions[x],axis=-1)-1))for x in ('A','B'))<1e-6
        gn,mag,C=geometric_normals(geo,F);face=unit(C);valid=np.linalg.norm(C,axis=1)>1e-12;source_sign=np.einsum('ni,nji->nj',face,src);good=lo&valid[:,None];ref_seam=seams(src);pair=exact(geo,F,np.ones(len(F),bool));row={'channel':k,'weight':w,'actualSharedSourcePosePSHA':hasharr(geo),'actualInheritedStrictPairs':len(pair),'actualInheritedDegenerateTriangles':int((~valid).sum()),'actualSourceNativeFieldSignOppositeFraction':float(np.mean(source_sign[good]<0)),'actualSourceSeamMaxDeg':float(ref_seam.max()),'arms':{}}
        for arm in ('A','B','static'):
            n=directions[arm];s=seams(n);ss=np.einsum('ni,nji->nj',face,n);delta=np.maximum(s-ref_seam,0);row['arms'][arm]={'supportOneRing':metric(n,src,lo),'actualAuthorActive':metric(n,src,aa),'wholeMainCorners':metric(n,src,np.ones(F.shape,bool)),'nativeUnitErrorMax':float(np.max(abs(np.linalg.norm(n,axis=-1)-1))),'newlyOppositeRelativeSourceFraction':float(np.mean((ss[good]<0)&(source_sign[good]>=0))),'actualSameRawVertexSeamMaxChangeDeg':float(delta.max()),'actualSameRawVertexSeamMaxDeg':float(s.max()),'held':[]}
        if w==1.:
            for y,cam in CAMS.items():
                coords=cam(geo);hit,bary,dep=raster(coords,F,cam.size,one_sided=False);shade={a:shades(hit,bary,n)[0]for a,n in directions.items()};mask=hit>=0;assert mask.any();support_pixel=lo[hit[mask]].any(1);active_pixel=aa[hit[mask]].any(1)
                for li,L in enumerate(LIGHTS):
                    t=shade['truth'][li];assert len(t)==mask.sum();imgs={a:img(z[li],mask)for a,z in shade.items()};
                    for a in ('A','B','static'):
                        p=shade[a][li];de=np.abs(p-t);tone=(p>.55)!=(t>.55);row['arms'][a]['held'].append({'actualYaw':y,'fixedLightID':li,'actualVisiblePixels':int(mask.sum()),'actualCommonMaskSHA':hasharr(mask),'actualGlobalDirectLightMAE':float(de.mean()),'actualGlobalToneDisagreement':float(tone.mean()),'sourceGeometrySupportVisibleCount':int(support_pixel.sum()),'sourceGeometrySupportDirectMAE':float(de[support_pixel].mean())if support_pixel.any()else None,'sourceAuthorActiveVisibleCount':int(active_pixel.sum()),'sourceAuthorActiveDirectMAE':float(de[active_pixel].mean())if active_pixel.any()else None});
                    for a in directions:
                        fn=ROOT/'truth-private'/f'{k}-y{y}-light{li}-{a}.png';Image.fromarray(imgs[a]).save(fn);files[fn.name]=sha(fn)
                    if (y,li)in ((0,0),(45,1),(75,2)):boards.append((k+' / actual yaw '+str(y)+' / fixed light '+str(li),[imgs[z]for z in ('truth','A','B','static')]))
        rows.append(row);print(k,w,'same geometry source strict',len(pair),'source actual support angular', {a:(round(row['arms'][a]['supportOneRing']['weightedRMSDegrees'],3),round(row['arms'][a]['actualAuthorActive']['weightedRMSDegrees'],3))for a in ('A','B','static')},flush=True)

def board_make(rows,dest):
    cw=240;ch=228;im=Image.new('RGB',(cw*4+20,78+len(rows)*(ch+32)),'#e8edf0');d=ImageDraw.Draw(im);f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',19);g=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',14);d.text((10,9),'Same actual source geometry | held original author normal field versus estimated normals',font=f,fill='#23384c');
    for i,n in enumerate(('Actual author stored field','A geometric normal delta','B minimal rotation transport','Static neutral normal (diagnostic)')):d.text((6+i*cw,49),n,font=g,fill='#23384c')
    for i,(k,z)in enumerate(rows):
        y=78+i*(ch+32);d.text((8,y),k,font=g,fill='#23384c')
        for j,a in enumerate(z):
            p=Image.fromarray(a);p.thumbnail((cw-6,ch));im.paste(p,(6+j*cw+(cw-p.width)//2,y+24))
    im.save(dest,quality=92)
board_make(boards,ROOT/'results/actual-held-normal-shading-comparison.jpg')
agg={}
for a in ('A','B','static'):
    rr=[x['arms'][a]for x in rows];end=[x['arms'][a]for x in rows if x['weight']==1];held=[h for x in end for h in x['held']];rrr={'actualEligibleChannelCount':len(Q),'actualQualifiedStateCount':len(rr),'meanEndpointSupportRMSDegrees':float(np.mean([x['supportOneRing']['weightedRMSDegrees']for x in end])),'worstEndpointSupportRMSDegrees':max(x['supportOneRing']['weightedRMSDegrees']for x in end),'worstEndpointSupportP95Degrees':max(x['supportOneRing']['unweightedP95Degrees']for x in end),'worstAllStateSupportRMSDegrees':max(x['supportOneRing']['weightedRMSDegrees']for x in rr),'worstAllStateSupportP95Degrees':max(x['supportOneRing']['unweightedP95Degrees']for x in rr),'meanEndpointAuthorActiveRMSDegrees':float(np.mean([x['actualAuthorActive']['weightedRMSDegrees']for x in end])),'worstEndpointAuthorActiveRMSDegrees':max(x['actualAuthorActive']['weightedRMSDegrees']for x in end),'worstEndpointAuthorActiveP95Degrees':max(x['actualAuthorActive']['unweightedP95Degrees']for x in end),'meanHeldGlobalDirectLightMAE':float(np.mean([h['actualGlobalDirectLightMAE']for h in held])),'meanHeldGlobalToneDisagreement':float(np.mean([h['actualGlobalToneDisagreement']for h in held])),'meanHeldGeometrySupportDirectMAE':float(np.mean([h['sourceGeometrySupportDirectMAE']for h in held if h['sourceGeometrySupportDirectMAE']is not None])),'meanHeldAuthorActiveDirectMAE':float(np.mean([h['sourceAuthorActiveDirectMAE']for h in held if h['sourceAuthorActiveDirectMAE']is not None])),'heldActualCameraLightCount':len(held),'maxNewOppositeFraction':max(x['newlyOppositeRelativeSourceFraction']for x in rr),'maxSeamChangeDeg':max(x['actualSameRawVertexSeamMaxChangeDeg']for x in rr),'normalUnitMaxError':max(x['nativeUnitErrorMax']for x in rr)}
    if a in 'AB':rrr['gates']={'actualNativeGeometryReadback':fr['arms'][a]['nativePIMorphNormalReadbackExact'],'endpointGeometrySupport':rrr['worstEndpointSupportRMSDegrees']<=15 and rrr['worstEndpointSupportP95Degrees']<=30,'allStateGeometrySupport':rrr['worstAllStateSupportRMSDegrees']<=15 and rrr['worstAllStateSupportP95Degrees']<=30,'targetAuthorActiveSupport':rrr['worstEndpointAuthorActiveRMSDegrees']<=15 and rrr['worstEndpointAuthorActiveP95Degrees']<=30,'heldNormalShadedLight':rrr['meanHeldGlobalDirectLightMAE']<=.06 and rrr['meanHeldGlobalToneDisagreement']<=.08,'unitSeamAndFacetSign':rrr['normalUnitMaxError']<=1e-6 and rrr['maxSeamChangeDeg']<=.25 and rrr['maxNewOppositeFraction']<=.02};
    agg[a]=rrr
A,B=agg['A'],agg['B'];rel={'primaryMeanSupportRMSGainOrNoninferiority':B['meanEndpointSupportRMSDegrees']<=(.85*A['meanEndpointSupportRMSDegrees']if A['meanEndpointSupportRMSDegrees']>5 else A['meanEndpointSupportRMSDegrees']+1),'lightMAENoninferiority':B['meanHeldGlobalDirectLightMAE']<=A['meanHeldGlobalDirectLightMAE']+.005,'toneNoninferiority':B['meanHeldGlobalToneDisagreement']<=A['meanHeldGlobalToneDisagreement']+.01,'actualAuthorActiveNoninferiority':B['meanEndpointAuthorActiveRMSDegrees']<=A['meanEndpointAuthorActiveRMSDegrees']+1,'facetAndSeamNoninferiority':B['maxNewOppositeFraction']<=A['maxNewOppositeFraction']+.01 and B['maxSeamChangeDeg']<=A['maxSeamChangeDeg']+.1,'BAllAbsolute':all(B['gates'].values())};out={'protocolSHA':fr['protocolSHA'],'candidateFreezeSHA':sha(ROOT/'results/candidate-freeze.json'),'actualSourceNormalQualificationSHA':sha(ROOT/'truth-private/actual-author-direction-lock-and-qualification.json'),'sourceEligibility':elig,'qualifiedSourceCaseCount':len(Q),'requestedCaseCount':len(KEYS),'minimumQualifiedToInterpret':2,'sourceQualificationFailure':False,'methodEvaluationExecuted':True,'actualNeutralAndAllPoseUnderlyingGeometryExactBetweenArms':True,'actualSourceOriginalInheritedStrictPairRange':[min(x['actualInheritedStrictPairs']for x in rows),max(x['actualInheritedStrictPairs']for x in rows)],'actualSourceInheritedDegenerateRange':[min(x['actualInheritedDegenerateTriangles']for x in rows),max(x['actualInheritedDegenerateTriangles']for x in rows)],'actualCamera':{str(k):c.describe()for k,c in CAMS.items()},'actualLightDirections':[z.tolist()for z in LIGHTS],'rows':rows,'aggregate':agg,'relativeGates':rel,'actualHeldPrivateRenderHashes':files,'actualBoardSHA':sha(ROOT/'results/actual-held-normal-shading-comparison.jpg'),'actualEvaluatorSec':time.perf_counter()-T0};dump(ROOT/'results/evaluation.json',out);print(json.dumps({'aggregate':agg,'relative':rel,'actualEvaluatorSec':out['actualEvaluatorSec']},indent=2),flush=True)
