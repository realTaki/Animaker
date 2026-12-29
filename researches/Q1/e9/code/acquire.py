"""Source actual native unmodified author ring and natural signed camera views: source qualification and private labels only."""
from model import *
m=Native();assert not(D/'truth-private/source-lock.json').exists()
actual_ring=m.sourceRing;P,I,UV=actual_ring;f=D/'truth-private/source-ring-P.npy';np.save(f,P)
actual_side=int(np.sign(P[:,0].mean()));assert np.all(np.sign(P[:,0])==actual_side)
# Natural camera yaws from source schedule, anonymous case IDs; no mirrored sources.
schedule=(('s1',60),('s2',-150),('s3',-25),('s4',105),('s5',25),('s6',-105),('s7',-60),('s8',150))
cases={};truth={}
for cid,y in schedule:
 head,ho=m.render(m.head,y,'head',True);leg,lo=m.render(m.leg(),y,'leg',True);a=cuequal(head,ho);b=ringqual(leg,lo)
 f1=D/f'observations/{cid}-leg.png';f2=D/f'observations/{cid}-head.png'
 cases[cid]={'absoluteYawMagnitude':abs(y),'localQualified':b['localQualified'],'anchorQualified':a['anchorQualified'],'legRGBFile':f1.name,'legRGBSHA':save_rgb(f1,leg),'headRGBFile':f2.name,'headRGBSHA':save_rgb(f2,head)}
 truth[cid]={'trueSignedYaw':y,'actualNativeRingSide':actual_side,'actualSourceLegQualification':b,'actualSourceHeadAnchorQualification':a}
 print(cid,y,'local?',b['localQualified'],'ringPixels',b['actualSourceVisibleRingPixels'],'anchor?',a['anchorQualified'],'pinPixels',a['actualRGBPinPixels'])
eligible=[x['trueSignedYaw']for k,x in truth.items()if cases[k]['localQualified'] and cases[k]['anchorQualified']]
passgate=sum(x['localQualified']for x in cases.values())>=6 and len(eligible)>=4 and min(eligible,default=0)<0<max(eligible,default=0)
save_json(D/'truth-private/source-lock.json',{'actualSourceRingPSHA':sha(f),'actualNativeRingSide':actual_side,'sourceCases':truth})
save_json(D/'observations/observation-lock.json',{'protocolSHA':sha(D/'protocol.md'),'sourceActualFBXSHA':m.FBXSHA,'sourceActualAtlasSHA':m.texSHA,'privateSourceLockSHA':sha(D/'truth-private/source-lock.json'),'minimumSourceGatePass':bool(passgate),'cases':cases})
print('source gate',passgate,'anchor yaws',eligible,'OBS LOCK',sha(D/'observations/observation-lock.json'))
