"""Reporting-only recovery after initial actual evaluation completed and missing PIL board imports prevented result save.
Existing six candidate arrays and all 45 actual PNGs remain untouched. Recompute same arithmetic, strictly verify saved RGB, report board from actual saved RGB bytes.
"""
from study import *
from PIL import ImageDraw,ImageFont
import study,textwrap
study.ImageDraw=ImageDraw;study.ImageFont=ImageFont
assert hf(D/'study.py')=='7bd4bd2833eb796e0197211230dd379da2191479e85df46c220d49daaed1c0cf'
assert hf(D/'protocol.sha256')=='b919b2b8bde12ec311c98515cf6c53229e12d7c0d90e4f5d23f6f47956b6d027'
assert hf(D/'original-pre-report-artifacts.sha256')=='10d5cc20a50f0e3dbcf58e3cfe3afbb622c408c8b537960b0356b66dde67f32d'
assert hf(D/'study.log')=='c32c8974ee5dd5335f1594bdfdade79754b1b73d1bad66f250fd79e01efd0486'
subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);subprocess.run(['sha256sum','-c','original-pre-report-artifacts.sha256'],cwd=D,check=True)
start=time.monotonic();fd=D/'frozen';assert hf(fd/'freeze.json')=='7550d53f21b4410082be8383b50ca5dc59666ae160e634034785ba52112dedb5';fr=json.loads((fd/'freeze.json').read_text())
A,tex=raw();g=load(A,target=False);q=json.loads((D/'source-qualification.json').read_text());assert attrs(g)==q['actualOriginalSourceNativeAttributes']==fr['actualSourceNativeAttrs'];V,T,L,W=neutral_links(g);assert ah(V)==q['actualOriginalMainTargetVSHA'] and ah(T)==q['actualOriginalMainTargetTSHA'] and ah(W)==q['actualSourceNeutralHostWeightSHA']
E,Y=trans_support(g['C_jacket'],V,T,W);assert E.tolist()==fr['actualTransitionEdges']and Y.tolist()==fr['actualTransitionDihedralPairIds'];center,span=camera(g,V);assert center.tolist()==fr['actualFixedCameraCenter'] and span==fr['actualFixedCameraSpan']
p=g['C_jacket']['P'][V];bb=W>0
tail=textwrap.dedent((D/'study.py').read_text().split(' # Actual true independent target native source field accessed after both sidecars frozen.',1)[1].split("if __name__=='__main__':main()",1)[0].split('\n',1)[1]);tailsha=sha(tail.encode())
def switch(old,new):
 global tail
 assert tail.count(old)==1,old
 tail=tail.replace(old,new)
switch("out=D/'evaluated';out.mkdir(exist_ok=False);dest=out/'private-rgb';dest.mkdir();rows={};ims={};neutral={}","out=D/'evaluated';dest=out/'private-rgb';assert dest.is_dir()and len(list(dest.glob('*.png')))==45 and not (out/'result.json').exists();rows={};ims={};neutral={};readback_count=0")
switch("Image.fromarray(src[0]).save(fn);row['sourceViews']", "saved=np.asarray(Image.open(fn).convert('RGB'));assert np.array_equal(saved,src[0]);readback_count+=1;ims[key,y,'T']=(saved,*src[1:]);row['sourceViews']")
switch("Image.fromarray(m[0]).save(fn);zz=", "saved=np.asarray(Image.open(fn).convert('RGB'));assert np.array_equal(saved,m[0]);readback_count+=1;ims[key,y,a]=(saved,*m[1:]);zz=")
switch("wr(out/'result.json',res);print('actual result SHA'", "assert readback_count==45;res['reportingRecovery']={'originalExactEvaluatorTailSHA':tailsha,'actualOriginalPreReportArtifactManifestSHA':hf(D/'original-pre-report-artifacts.sha256'),'actualAllSavedRGBComparedPixelExact':readback_count,'actualSourceCandidateReconstructionOrRegeneration':False,'originalExecutionTimingS':'original wall 32s; exact original evaluator timing not persisted','actualRecoveryElapsedS':time.monotonic()-start,'scope':'Original missing PIL imports after all source-relative evaluation loops. Same exact original score arithmetic, existing RGB originals immutable after pixel-by-pixel comparison; source-owner/alpha/neutral reference arithmetic reconstructed; board actual saved RGB, no new candidate or numerical gate change.'};wr(out/'result.json',res);print('actual result SHA'")
exec(compile(tail,str(D/'study.py')+':recovery-original-evaluator-tail','exec'),globals())
subprocess.run(['sha256sum','-c','original-pre-report-artifacts.sha256'],cwd=D,check=True)
