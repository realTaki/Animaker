"""Source-only qualification; no alternate diagonal score, selection, or held state."""
from source import *
import time
if __name__=='__main__':
 cfg=json.load(open(D/'config.json'));g,p=get_source();z={n:part(g,p,n)for n in NAMES}
 q={n:native_source_qualify(x)for n,x in z.items()};dev=[]
 for c,m in states(p,cfg['developmentStates']):
    row={'sourceCase':c,'nativeOriginal':{}}
    for n in NAMES:
        x=m[n];assert np.array_equal(x.triangles,z[n]['F']);_,first,inv=exact_weld(z[n]['raw']['POSITION'],z[n]['F']);err=float(np.linalg.norm(x.points-x.points[first][inv],axis=1).max());assert err<=1e-8
        row['nativeOriginal'][n]=smry(x.points,x.triangles);row['nativeOriginal'][n]['nativeDuplicateSeamMaxM']=err
    dev.append(row);print(c['id'],[(n,v['nativeWithinCellHingeDegreesP95Max'],v['nativeNegativeGapFacingFaces'],v['nativePairedVertexGapMmPercentiles'],v['nativeAllWallTriangleQualityP05Min'])for n,v in row['nativeOriginal'].items()],flush=True)
 (D/'qualification.json').write_text(json.dumps({'scope':'Original native source geometry only; original exact existing matched diagonal, rest and 2 development original authored source poses. No alternate diagonal score/selection, no held poses read. Authored motion not motion capture.','actualSourceSHA256':SH,'actualSourceFileBytes':SRC.stat().st_size,'actualShells':q,'actualDevelopmentOriginal':dev},indent=2,allow_nan=False)+'\n')
