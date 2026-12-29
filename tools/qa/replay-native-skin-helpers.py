"""Repeat opt-in Q9/e33 palette and Q9/e38 equivalent-sum implementation parity.

Supply authorized original study directories, source models and raw source
mapping locally. The script creates a NEW private output directory. Only its
aggregate JSON receipts may be shared. No modeling, refit or default mutation.
"""
import argparse
import ast
from copy import deepcopy
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def require(ok,message):
    if not ok: raise ValueError(message)


def lock(d, entries):
    for p,h in entries.items():
        require(sha(d/p)==h,'Historical identity mismatch: '+p)


def write(p,v):
    p.write_text(json.dumps(v,indent=2)+'\n')


PALETTE_LOCK={
    'glb.py':'9cea0305f888192b034ef6fa4a4ad53b2fb4a28083fc2cb8e66b376a8b66e3ae',
    'verify-native.py':'f6f6300ee50c3c36b9e4737f9baf17b4a4838ca6894418ac255b44debccb50e8',
    'validate.py':'8d44253b373a40b09425b7fcf1646fc0846ee24e5140a4f15df3f94f1d28c29a',
    'capture.py':'33a7aafd1673675e04b6746f0f058926c0f7c41ebc8b7a2aed89a02fcd54590b',
    'viewer.bundle.js':'13e7c743e872b86a0efc44684cdf07b120aeb687beb731fb4c64a242d27d4836',
    'config.json':'e1cf2d1bb5e263cfbc366afa5696e2ae7aabb9fac58f87fba5471487b7c10f88',
    'candidate-receipt.json':'3e25337d0b3986519b84b498a890200066f04d1d1be81f176166417e1429e265',
    'independent-native-readback.json':'741528334048d666d46d945614764c7e3493a532bd0356184cdba085e9fb4d9b',
    'held-render/receipt.json':'17f8a5896d4a7582ee666557d4b42a55b62d9e007595ad5a6924ae8ed50cd7db',
    'official-validation/receipt.json':'c80bba0d2b5bef7d6604ef857c4ca51cb4eb4495103e086193f3f6404af8df7a',
}
EQ_LOCK={
    'export_native.py':'dde491ef157f8a080ca9ee0e4cdbb53bf8d4f820cb95b0429bb3ab10288cfbc6',
    'evaluate.py':'e25f8ab3a9cf241a26821906b259c0ebd650659b3944a2016dcf3e2758726ab6',
    'common-T-receipt.json':'c93d86e0c8ed82152892475a638409ef8c643892be8f807736a9619cc85fbbd9',
    'actual-mapped-matrix-qualification.json':'6b03119580161f1e1e103d1132b5065a235ed6aaaa80144cb69db1e9ed74dad4',
    'export-receipt.json':'54162df81ed8e8d3652d65cdc5ea0b2c0a92b0ff8af9ef7036b37d35623d386d',
    'evaluation-result.json':'375a4aa7d0982051cea66f1b340ebb34805bd51b26f82bbd3d604f091d52075a',
    'actual-contact-identities.json':'420effedc99e71518b7d1a29d2e9f51133fdb533ca5e74c8b3795eb8dd88ca7e',
}


def run(p,script,*args):
    subprocess.run([sys.executable,str(p/script),*map(str,args)],cwd=p,check=True)


def palette(a):
    from native_skin_palette import compact_native_skin_palette
    s=a.palette_study;lock(s,PALETTE_LOCK)
    d=a.output/'palette';d.mkdir();(d/'candidates').mkdir()
    original=read(s/'candidate-receipt.json');cfg=read(s/'config.json')
    source_paths={'Willow':a.willow,'Pilot':a.pilot}
    receipts={}
    for role,f in source_paths.items():
        require(sha(f)==original['roles'][role]['actualSourceSHA256'],'Original role source mismatch')
        out,rec=compact_native_skin_palette(f.read_bytes())
        require(rec['candidateSHA256']==original['roles'][role]['actualCandidateSHA256'],'Native output byte parity failed')
        (d/'candidates'/f'{role}.glb').write_bytes(out);receipts[role]=rec
    if a.existing_palette_replay:
        # Fresh actual readbacks can be verified without another same render.
        q=a.existing_palette_replay
        require(all(sha(q/'candidates'/f'{role}.glb')==rec['candidateSHA256'] for role,rec in receipts.items()),'Existing replay candidate identity mismatch')
    else:
        q=d
        shutil.copyfile(s/'candidate-receipt.json',d/'candidate-receipt.json')
        # The exact original frozen implementation is pinned above. Only local
        # paths are adapted; no cases, renderer, metrics or validator profile.
        g=(s/'glb.py').read_text()
        for role,f in source_paths.items():
            old=cfg['assets'][role+'-A'];require(old in g,'Old source path missing')
            g=g.replace(old,str(f))
            cfg['assets'][role+'-A']=str(f)
            cfg['assets'][role+'-B']=str(d/'candidates'/f'{role}.glb')
        (d/'glb.py').write_text(g)
        v=(s/'verify-native.py').read_text();v,n=re.subn(r"R=Path\('[^']+'\)",'R=Path('+repr(str(a.repo))+')',v,count=1)
        require(n==1,'Native checker path adapter mismatch');(d/'verify-native.py').write_text(v)
        v=(s/'validate.py').read_text();v,n=re.subn(r"CLI=Path\('[^']+'\)",'CLI=Path('+repr(str(a.validator))+')',v,count=1)
        require(n==1,'Validator path adapter mismatch');(d/'validate.py').write_text(v)
        v=(s/'capture.py').read_text()
        if a.browser:
            require("'/snap/bin/chromium'" in v,'Browser adapter mismatch')
            v=v.replace("'/snap/bin/chromium'",repr(str(a.browser)),1)
        if a.browser_temp:
            v,n=re.subn(r"dir='[^']+'\)\);S=",lambda m:'dir='+repr(str(a.browser_temp))+'));S=',v,count=1)
            require(n==1,'Browser temporary directory adapter mismatch')
        (d/'capture.py').write_text(v)
        shutil.copyfile(s/'viewer.bundle.js',d/'viewer.bundle.js');write(d/'config.json',cfg)
        run(d,'verify-native.py');run(d,'validate.py');run(d,'capture.py','config.json','held-render')
    new=read(q/'independent-native-readback.json');old=read(s/'independent-native-readback.json')
    poseRows=[]
    for role in receipts:
        nn=new['roles'][role];oo=old['roles'][role]
        require(nn['nativeRows']==oo['nativeRows'] and nn['actualPoseComparisons']==oo['actualPoseComparisons'],'Direct native payload/pose parity failed')
        for p in nn['actualPoseComparisons']:
            require(p['actualMaxPosedWorldErrorM']==0 and p['actualOriginalFloat32WorldSHA256']==p['actualCandidateFloat32WorldSHA256'],'Native world parity failed')
            poseRows.append({'role':role,'case':p['actualCase']['id'],'actualV':p['actualV'],'worldSHA256':p['actualOriginalFloat32WorldSHA256'],'maxErrorM':p['actualMaxPosedWorldErrorM']})
    require(len(poseRows)==14,'Unexpected pose roster')
    valid=read(q/'official-validation/receipt.json');old=read(s/'official-validation/receipt.json');official=[]
    require(valid['actualOfficialBinarySHA256']==old['actualOfficialBinarySHA256'],'Official validator binary mismatch')
    for role in receipts:
        for arm in ('A','B'):
            x=valid['actualRoles'][role][arm];y=old['actualRoles'][role][arm]
            require(x['actualInputSHA256']==y['actualInputSHA256'] and x['actualReturncode']==y['actualReturncode'],'Validator input/return code mismatch')
            norm=lambda t:{k:v for k,v in t['actualReport'].items() if k not in ('input','executionTimeMs')}
            require(norm(x)==norm(y),'Official diagnostic/summary parity failed')
            errs=[z['code'] for z in x['actualReport']['diagnostics'] if z['severity']=='error']
            official.append({'role':role,'arm':arm,'valid':x['actualReport']['valid'],'returnCode':x['actualReturncode'],'actualErrorCodeCounts':{k:errs.count(k) for k in sorted(set(errs))},'allDiagnosticsNodesSummaryExactExceptPathTime':True})
    rec=read(q/'held-render/receipt.json');old=read(s/'held-render/receipt.json')
    require(rec['inputSHA256']==old['inputSHA256'],'Render input identities changed')
    rows=[]
    for x,y in zip(rec['records'],old['records']):
        nr=lambda z:{k:v for k,v in z.items() if k!='actualRenderMilliseconds'}
        require(nr(x)==nr(y),'Ordinary actual renderer parity failed')
        id=x['id']
        for base,r0 in ((q,rec),(s,old)):
            require(sha(base/'held-render'/f'{id}.npz')==r0['actualFrameNPZSHA256'][id],'Actual frame hash mismatch')
        with np.load(q/'held-render'/f'{id}.npz',allow_pickle=False) as f,np.load(s/'held-render'/f'{id}.npz',allow_pickle=False) as g:
            require(f.files==g.files and all(np.array_equal(f[k],g[k]) for k in f.files),'Actual frame pixel parity failed')
        rows.append({'id':id,'colorSHA256':x['actualGBufferHashes']['color'],'worldSHA256':x['actualPoseWorldFloat32SHA256'],'allActualPixelsExact':True})
    require(len(rows)==len(rec['records'])==len(old['records'])==28,'Unexpected stock record count')
    for row in rows:
        if '-A-' in row['id']:
            b=next(z for z in rows if z['id']==row['id'].replace('-A-','-B-',1))
            require((row['colorSHA256'],row['worldSHA256'])==(b['colorSHA256'],b['worldSHA256']),'Actual A/B RGBA or world mismatch')
    return {'scope':'Optional Q9/e33 native byte/physical pose/render/strict-validator implementation replay; no arbitrary GLB support or official overall valid claim.',
            'historicalLocks':PALETTE_LOCK,'candidateReceipts':receipts,'actualDirectPoseCount':len(poseRows),'actualOrdinaryRecordCount':len(rows),
            'allStockPairsRGBAWorldExact':True,'poses':poseRows,'ordinary':rows,'official':official}


def load_pinned_definitions(path,names,scope):
    # Execute only exact named definitions, not author top-level private paths,
    # output mutations, fitting or acquisition. Full script hash locked above.
    root=ast.parse(path.read_text());body=[n for n in root.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    require({n.name for n in body}==set(names),'Historical definitions missing')
    exec(compile(ast.Module(body=body,type_ignores=[]),path.name,'exec'),scope)
    return scope


def equivalence(a):
    from equivalent_skin_weights import qualify_equivalence,sum_equivalent_weights
    from posed_glb import PosedGLB
    from strict_crossing_gate import exact,cross_exact
    s=a.equivalence_study;lock(s,EQ_LOCK)
    c=read(s/'common-T-receipt.json');old=read(s/'export-receipt.json')
    t=s/'private-T-full8.glb';b=s/'private-B.glb'
    require(sha(t)==c['common_T_sha256'] and sha(b)==old['candidate_arms']['B']['sha256'],'Original actual native inputs mismatch')
    g=PosedGLB(t);orig=PosedGLB(b)
    defs=load_pinned_definitions(s/'export_native.py',{'Appender','matrix'},{'np':np,'copy':copy,'struct':struct,'json':json})
    mapping=read(s/'actual-mapped-matrix-qualification.json')['actual_group_matrix_comparisons']
    names=[g.nodes[j]['name'] for j in g.doc['skins'][0]['joints']]
    require(len(set(names))==len(names),'Actual native joint names ambiguous')
    rep=np.arange(len(names));sup=[]
    for j,rec in mapping.items():
        i=names.index(j);rep[i]=names.index(rec['representative']);sup.append(i)
    supers=np.array(sup);mat=[];states={}
    for clip,rec in c['source_candidate_native_actual_motion_qualification'].items():
        ts=g.clip_keys(clip);tm=(ts[:-1]+ts[1:])*.5
        require((len(ts),len(tm))==(rec['key_count'],rec['midpoint_count']),'Actual native matrix time roster mismatch')
        M=np.array([defs['matrix'](g,clip,float(z))for z in np.r_[ts,tm]])
        maximum=float(abs(M[:,sup]-M[:,rep[sup]]).max())
        require(maximum==rec['max_actual_native_helper_matrix_difference'],'Historical matrix qualification mismatch')
        states[clip]={'keys':len(ts),'midpoints':len(tm),'maxMatrixDifference':maximum};mat.append(M)
    allM=np.concatenate(mat);q=qualify_equivalence(allM,rep,supers)
    app=defs['Appender'](g);receipts={};allAffected=set()
    for i,k,n,p in g.surfaces():
        at=p['attributes'];N=sum(v.startswith('WEIGHTS_')for v in at)
        if N!=2:continue
        J=np.hstack([g.array(at[f'JOINTS_{j}'])for j in range(N)])
        W=np.hstack([g.array(at[f'WEIGHTS_{j}'])for j in range(N)]).astype(np.float32)
        m=(W>0).sum(1)>4;allAffected.update(J[m][W[m]>0].tolist())
        j0,w0,rr=sum_equivalent_weights(J,W,allM,rep,supers)
        oldp=next(v for a0,b0,n0,v in orig.surfaces()if n0==n)['attributes']
        require(j0.tobytes()==orig.array(oldp['JOINTS_0']).tobytes() and w0.tobytes()==orig.array(oldp['WEIGHTS_0']).astype(np.float32).tobytes(),'Historical native affected rows mismatch')
        require(j0[~m].tobytes()==J[~m,:4].tobytes() and w0[~m].tobytes()==W[~m,:4].tobytes(),'Protected rows changed')
        aa=app.doc['meshes'][g.nodes[i]['mesh']]['primitives'][0]['attributes']
        aa['JOINTS_0']=app.add(j0,'VEC4',5123);aa['WEIGHTS_0']=app.add(w0,'VEC4',5126);aa.pop('JOINTS_1');aa.pop('WEIGHTS_1')
        receipts[n]=rr
    require(allAffected==set(sup) and sum(x['affectedRows']for x in receipts.values())==907,'Unexpected affected native support')
    require(len(sup)==26 and q.states==880,'Unexpected fixed matrix roster')
    d=a.output/'equivalence';d.mkdir();p=d/'private-B.glb';app.write(p)
    require(sha(p)==sha(b),'Exact native output parity failed')
    # Direct actual original/candidate source-relative geometry/physical readback.
    source=read(s/'evaluation-result.json');history=read(s/'actual-contact-identities.json')
    require(sha(a.rawmap)=='8c7f6c7a0a65661b19742cfdad641367808f9fbdd14aee60c691885274a9b7e5','Exact source raw incidence map mismatch')
    f=load_pinned_definitions(s/'evaluate.py',{'broad','cross_selected','contacts','count','ids','novelty'},{'np':np,'exact':exact,'cross_exact':cross_exact})
    T=g;B=PosedGLB(p);phy={};sel={};mask={}
    with np.load(a.rawmap,allow_pickle=False) as raw:
        for i,k,n,primitive in T.surfaces():
            at=primitive['attributes'];N=sum(x.startswith('WEIGHTS_')for x in at)
            W=np.hstack([T.array(at[f'WEIGHTS_{j}'])for j in range(N)])
            m=(W>0).sum(1)>4;F=T.triangles(n,primitive)
            _,ix,inv=np.unique(raw[n.rsplit('/',1)[0]+'_raw'],return_index=True,return_inverse=True)
            phy[n]=(ix,inv[F]);mask[n]=m
            if m.any():sel[n]=m[F].any(1)
    require(sum(int(x.sum())for x in mask.values())==907,'Physical source mask mismatch')
    held=[];rows=[]
    for row,previous in zip(source['states'],history):
        clip,tm=row['clip'],row['time']
        require((clip,tm,row['phase'])==(previous['clip'],previous['time'],previous['phase']),'Historical physical roster mismatch')
        A={z.name:z for z in T.parts(clip=clip,time=tm)};BB={z.name:z for z in B.parts(clip=clip,time=tm)}
        ca=f['contacts'](A,phy,sel);cb=f['contacts'](BB,phy,sel);novel=f['novelty'](ca,cb)
        require(f['ids'](ca)==previous['source_pairs'] and f['ids'](cb)==previous['B_pairs'] and f['ids'](novel)==previous['B_novel'],'Exact source-relative native contact identities mismatch')
        mm=np.concatenate([np.linalg.norm(A[n].points[mask[n]]-BB[n].points[mask[n]],axis=1)*1000 for n in A])
        rms=float(np.sqrt(np.mean(mm**2)))
        require(len(mm)==907 and abs(rms-row['arms']['B']['RMS_mm'])<1e-11,'Frozen native position error mismatch')
        require(all(np.array_equal(A[n].points[~mask[n]],BB[n].points[~mask[n]]) for n in A),'Protected posed geometry changed')
        if row['phase'].startswith('held'):held.append(mm)
        rows.append({'clip':clip,'time':tm,'phase':row['phase'],'sourceCount':f['count'](ca),'candidateCount':f['count'](cb),'novelCount':f['count'](novel),'affectedRMSmm':rms})
    require(len(rows)==len(source['states'])==len(history)==37 and len(held)==32,'Unmatched physical roster')
    rms=float(np.sqrt(np.mean(np.concatenate(held)**2)))
    require(abs(rms-source['actual_arms']['B']['actual_pooled_held_907_rows_RMS_mm'])<1e-11,'Frozen held RMS mismatch')
    return {'scope':'Actual equivalent-class sum on fixed native roster only, pair IDs and source geometry reread. No arbitrary motion/continuous equivalence claim.',
            'historicalLocks':EQ_LOCK,'commonSourceSHA256':sha(t),'originalCandidateSHA256':sha(b),'newCandidateSHA256':sha(p),
            'actualMatrixSupportJointCount':len(sup),'actualQualifiedStateCount':q.states,'actualMaximumMatrixDifference':q.max_abs_difference,
            'actualCaseCounts':states,'actualOwners':receipts,'actualAffectedRows':907,'exactNativeOutputBytes':True,'allUnchangedRowsExact':True,
            'actualStateCount':len(rows),'actualHeldStateCount':len(held),'actualHeldAffectedRMSmm':rms,
            'actualSourceStrictPairOccurrences':sum(r['sourceCount'] for r in rows),'actualCandidateStrictPairOccurrences':sum(r['candidateCount'] for r in rows),
            'actualNovelStrictPairOccurrences':sum(r['novelCount'] for r in rows),'allHistoricalSourceAndCandidatePairIdentitiesExact':True,
            'allUnaffectedWorldGeometryExact':True,'physicalRows':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--module-root',type=Path,help='Optional isolated candidate tree; default repo')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--palette-study',type=Path);p.add_argument('--willow',type=Path);p.add_argument('--pilot',type=Path)
    p.add_argument('--validator',type=Path);p.add_argument('--browser',type=Path);p.add_argument('--browser-temp',type=Path)
    p.add_argument('--existing-palette-replay',type=Path,help='Read exact already executed fresh native scratch, without rendering again')
    p.add_argument('--equivalence-study',type=Path);p.add_argument('--rawmap',type=Path)
    a=p.parse_args()
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,v.resolve())
    require(a.palette_study is not None or a.equivalence_study is not None,'Select at least one actual study')
    a.output.mkdir(exist_ok=False);root=a.module_root or a.repo
    sys.path[:0]=[str(root/'base/rig'),str(root/'base/qa'),str(a.repo/'base/qa')]
    if a.palette_study:
        require(a.willow and a.pilot and (a.validator or a.existing_palette_replay),'Supply both role sources and strict validator or actual existing replay')
        write(a.output/'palette-replay.json',palette(a))
    if a.equivalence_study:
        require(a.rawmap is not None,'Supply actual raw incidence map')
        write(a.output/'equivalence-replay.json',equivalence(a))
    print('Actual source-safe replay receipts saved; source/native output remains private.')

if __name__=='__main__':main()
