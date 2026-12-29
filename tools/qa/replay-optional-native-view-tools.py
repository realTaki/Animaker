"""Scoped exact native readback of opt-in view helpers, no fitting or scoring changes.

Uses the immutable authorized private study directories and standard local
runtime already used by Q9/e4 and Q10/e3. Output must be a new private directory;
only scalar/digest receipt is shareable. No original asset or study is edited.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,shutil,subprocess,sys
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def require(p, h):
    if sha(p) != h:
        raise ValueError(f"source identity mismatch: {Path(p).name}")


def write(p, value):
    Path(p).write_text(json.dumps(value,indent=2)+"\n")


def import_file(p):
    spec=importlib.util.spec_from_file_location("selective_outline",p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def replay_outline(study, helper):
    source_lock={
        'helper-parity.json':'5d5815eae99242a71a6ffcc6d3202221d86ecbe1f8eafabc5e2050e16dc5b27b',
        'source-qualification.json':'9778eedffa73bf2439e3fce451156c94cceb89cb0daff30bed7d449322a347e3',
        'held-render/receipt.json':'b8c99dae2cb265c0ec866cc52a77a8a22c23ff21d8f5b30c1bfcba5c13087143',
        'evaluation/result.json':'6b5f18988f29c6123fd131adb5556044caf07fc2c82f411820eccc7b9fe7add1',
    }
    for n,h in source_lock.items():require(study/n,h)
    prior=read(study/'helper-parity.json');q=read(study/'source-qualification.json');rec=read(study/'held-render/receipt.json');res=read(study/'evaluation/result.json')
    assert res['actualHeldCaptureSHA256']==source_lock['held-render/receipt.json']
    exact={x['id']:x for x in prior['actualCases']};module=import_file(helper);rows=[]
    for k in rec['records']:
        c=k['sourceCase'];i=c['id'];f=study/'held-render'/f'{i}.npz'
        require(f,rec['actualFrameNPZSHA256'][i])
        with np.load(f,allow_pickle=False) as a,np.load(study/'evaluation'/f'{i}-outline-masks-private.npz',allow_pickle=False) as m:
            owner=a['owner'][:,:,0].astype(int)+256*a['owner'][:,:,1].astype(int)
            v=a['depth'].astype(float)
            d=v[:,:,0]/256+v[:,:,1]/65536+v[:,:,2]/16777216+v[:,:,3]/(255*16777216)
            z=k['actualCamera']['near']+d*(k['actualCamera']['far']-k['actualCamera']['near'])
            n=a['normal'][:,:,:3].astype(float)/127.5-1.
            n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-20)
            inputs=[owner,z,n,m['protected'],m['roi']]
            before=[hashlib.sha256(v.tobytes()).hexdigest() for v in inputs]
            out=module.selective_outline_mask(*inputs,q['roles'][c['role']]['actualHeadSkinHeightM'])
            hx=hashlib.sha256(out.tobytes()).hexdigest()
            xor=int(np.count_nonzero(out!=m['B']))
            imm=before==[hashlib.sha256(v.tobytes()).hexdigest() for v in inputs]
            assert out.shape==owner.shape and out.dtype==bool and xor==0 and hx==exact[i]['maskSHA256'] and imm,i
            rows.append({'id':i,'fineShape':list(out.shape),'actualMaskSHA256':hx,'priorMaskSHA256':exact[i]['maskSHA256'],'actualMaskXOR':xor,'inputBuffersExact':imm})
    assert len(rows)==19==prior['actualExactCases']
    return {'sourceHistoricalLocks':source_lock,'sourceHistoricalOperatorSHA256':prior['actualHelperSHA256'],'adoptedOperatorSHA256':sha(helper),'actualExactCases':len(rows),'noNewRenderingOrFit':True,'rows':rows}


def replay_animated(study, helper, checkout, out):
    source_lock={
        'actual-board.json':'5bfdafcfebca11eb71591fd0f2632cc2bb35e47947180c70bff6517c6ac2b6c2',
        'config.json':'a08ca8b48bb82f73c79932cf59112be184acff58c07c1268488226ba3db2a6ff',
        'viewer.mjs':'b925732fb0859bf712ab75537286ca4efb414f92fa3bfbad241d9dfef7b34ac7',
        'capture.py':'867d3d2a4fcd987876aec098bc646e50b93a0e9ca0a0beeeb7df3404560fbc10',
        'animated-bounds.mjs':'1efad41033e995bb616f3cfed06664e724a716890a756c8bfabe59d6c74734eb',
    }
    for n,h in source_lock.items():require(study/n,h)
    old=read(study/'actual-board.json');c=read(study/'config.json')
    assert len(c['cases'])==14
    for role,f in c['assets'].items():require(Path(f),old['inputSHA256'][role])
    out.mkdir(exist_ok=False)
    for n in ('viewer.mjs','capture.py'):shutil.copyfile(study/n,out/n)
    shutil.copyfile(helper,out/'animated-bounds.mjs')
    (out/'node_modules').symlink_to(checkout/'node_modules',target_is_directory=True)
    # Preserve exactly the original 14 quality cases and all four arms. Omit
    # warm timing repetitions: this is correctness replay, not a new speed trial.
    timing_original=c['timedOrders'];c['timedOrders']=[]
    write(out/'config-quality-only.json',c)
    with (out/'build.log').open('w') as f:
        subprocess.run([str(checkout/'node_modules/.bin/esbuild'),'viewer.mjs','--bundle','--format=iife','--outfile=viewer.bundle.js'],cwd=out,stdout=f,stderr=subprocess.STDOUT,check=True)
    with (out/'capture.log').open('w') as f:
        subprocess.run([sys.executable,str(out/'capture.py'),str(out/'config-quality-only.json'),str(out/'native-quality.png')],cwd=out,stdout=f,stderr=subprocess.STDOUT,check=True)
    actual=read(out/'native-quality.json')
    assert actual['inputSHA256']==old['inputSHA256'] and actual['capture']==old['capture']
    roles={};count=0;fallback=0
    for role,previous in old['roles'].items():
        fresh=actual['roles'][role];rr=[]
        assert fresh['native']['nativeV']==previous['native']['nativeV']
        for arm in ('B','A','C','D'):
            assert len(fresh['quality'][arm])==len(previous['quality'][arm])
        for bi,pref in enumerate(previous['quality']['B']):
            case=pref['case'];base=fresh['quality']['B'][bi];assert case==base['case']
            readings={}
            for arm in ('B','A','C','D'):
                p=previous['quality'][arm][bi];r=fresh['quality'][arm][bi]
                assert p['case']==r['case']==case and p['time']==r['time']
                assert r['actualRGBAPixelSHA256']==p['actualRGBAPixelSHA256'],(role,case,arm,'pixels')
                po=p['actualPoseBounds'];rn=r['actualPoseBounds']
                assert rn['actualPoseWorldFloat32SHA256']==po['actualPoseWorldFloat32SHA256']==base['actualPoseBounds']['actualPoseWorldFloat32SHA256']
                assert rn['actualV']==po['actualV']
                if arm in ('C','D'):
                    assert r['vsNoCull']['differentPixels']==0
                    assert r['actualRGBAPixelSHA256']==base['actualRGBAPixelSHA256']
                    assert rn['actualOutsideSphereVertices']==0 and rn['actualMaxOutsideSphereM']<=1e-6
                readings[arm]={'historicalPixelSHA256':p['actualRGBAPixelSHA256'],'replayPixelSHA256':r['actualRGBAPixelSHA256'],'worldFloat32SHA256':rn['actualPoseWorldFloat32SHA256'],'vertexCount':rn['actualV'],'outsideSphereVertexCount':rn['actualOutsideSphereVertices'],'maxOutsideSphereM':rn['actualMaxOutsideSphereM'],'boundModes':r['boundModes']}
            fallback+=readings['D']['boundModes'].get('active native morph',0)
            count+=1;rr.append({'case':case,'arms':readings})
        roles[role]={'actualCases':len(rr),'actualDValidCaches':fresh['native']['actualDValidCaches'],'actualDJointBoxes':fresh['native']['actualDJointBoxes'],'rows':rr}
    assert count==14 and fallback==21,(count,fallback)
    return {'sourceHistoricalLocks':source_lock,'sourceGLBSHA256':old['inputSHA256'],'adoptedOperatorSHA256':sha(helper),'replayQualityConfigSHA256':sha(out/'config-quality-only.json'),'originalTimedOrdersOmitted':timing_original,'replayBundleSHA256':sha(out/'viewer.bundle.js'),'replayPrivateReceiptSHA256':sha(out/'native-quality.json'),'replayPrivateImageSHA256':sha(out/'native-quality.png'),'actualNative14Cases':count,'actualQualityRows':count*4,'all56RGBAHashExactToHistorical':True,'all56WorldFloat32HashExactToHistorical':True,'all28DynamicArmsPixelExactToNoCullAndEnclosed':True,'actualMorphFallbackOccurrences':fallback,'noNewPerformanceClaim':True,'roles':roles}


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--checkout',type=Path,required=True)
    a.add_argument('--helper-root',type=Path,required=True,help="directory containing repo-relative optional module paths")
    a.add_argument('--animated-study',type=Path,required=True)
    a.add_argument('--outline-study',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    p=a.parse_args();o=p.out.resolve();o.mkdir(exist_ok=False)
    x=replay_outline(p.outline_study.resolve(),p.helper_root/'base/qa/selective_outline.py')
    write(o/'outline-replay.json',x)
    y=replay_animated(p.animated_study.resolve(),p.helper_root/'base/preview/animated-skin-bounds.mjs',p.checkout.resolve(),o/'animated-private-capture')
    write(o/'animated-replay.json',y)
    print(json.dumps({'outlineExactCases':x['actualExactCases'],'animatedExactCases':y['actualNative14Cases'],'dynamicEnclosureRows':28,'nativeRGBAAndWorldRows':56,'actualMorphFallbackOccurrences':y['actualMorphFallbackOccurrences'],'outlineReceiptSHA256':sha(o/'outline-replay.json'),'animatedReceiptSHA256':sha(o/'animated-replay.json')},indent=2))

if __name__=='__main__':main()
