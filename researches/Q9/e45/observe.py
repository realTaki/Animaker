"""Only training observation extraction process reads actual withheld native Highheels. No target P saved."""
from source import *
from raster import *
if __name__=='__main__':
 for l in (D/'prereg.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 c=cfg();p,z=source();q=json.load(open(D/'qualification.json'))
 assert S(D/'allowed/basis.npz')==q['actualSanitizedKnownBasisSHA256'];P,dup=name_pose(p,z,{c['target']:1.});F=z['F'][z['roi']]
 obs={};masks={}
 for cam in c['trainingCameras']:
    m=mask(P,F,c,cam);sec=sections(m,c,cam);assert m.sum()>=1000 and not border(m)and sum(x[0] is not None for x in sec)>=8
    masks[cam['id']]=m.astype(np.uint8);obs[cam['id']]={'actualCamera':cam,'actualTrueNativeProjectedForegroundPixels':int(m.sum()),'actualSourceObservedSectionsM':sec,'actualSourceMaskSHA256':digest(m.astype(np.uint8)),'actualBoundaryNotClipped':True}
 np.savez_compressed(D/'allowed/training-masks.npz',**masks)
 (D/'allowed/training-observations.json').write_text(json.dumps({'scope':'Actual original withheld author Highheels=1 native source, known original left-foot region isolation, fixed calibrated side/top orthographic true projected silhouettes and source section intervals. Target actual full P never serialized/passed to fitter; source coordinate hash for provenance only. No held camera or pose labels.','actualSourceSHA256':EXPECTED['native'],'actualTargetMorphName':c['target'],'actualTargetNativePoseSHA256':digest(P.astype('<f8')),'actualNativeDuplicatePoseMaxM':dup,'actualTrainingMaskFileSHA256':S(D/'allowed/training-masks.npz'),'views':obs},indent=2,allow_nan=False)+'\n')
 print(obs,flush=True)
