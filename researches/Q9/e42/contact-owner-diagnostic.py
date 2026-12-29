"""Already-scored exact original face-pair events grouped by actual fixed original context owner."""
from pathlib import Path
from collections import Counter
import numpy as np,json
from glb import S
D=Path(__file__).parent;g=json.load(open(D/'geometry-result.json'));rows=[];total=Counter();byShell={}
for h in g['actualRows']:
 c=h['case']['id']
 for n,s in h['shells'].items():
    f=D/'private-geometry'/f'{c}-{n[:-2]}.npz';assert S(f)==g['actualPrivateWitnessSHA256'][f.name]
    v=np.load(f);a={tuple(map(int,z))for z in v['sourceContextPairs']};b={tuple(map(int,z))for z in v['candidateContextPairs']};new=b-a
    assert len(new)==s['fixedContext']['actualNovelExactOriginalFacePairOccurrences']
    lab=v['contextExactOriginalFaceIDs'];ct=Counter(str(lab[j,0])for i,j in new);total.update(ct);byShell.setdefault(n,Counter()).update(ct)
    rows.append({'actualState':c,'actualShell':n,'actualNovelExactOriginalTrianglePairOccurrences':len(new),'byFixedOriginalOwner':dict(ct.most_common())})
out={'scope':'Independent arithmetic on existing exact native frozen context witness arrays, no new geometry/collision run. Counts grouped by original owning node/primitive, not proof intended vs accidental physical contact; all gates unchanged.','actualGeometryResultSHA256':S(D/'geometry-result.json'),'actualNovelOriginalContextOwnerCounts':dict(total.most_common()),'actualNovelOriginalContextOwnerCountsByShell':{n:dict(v.most_common())for n,v in byShell.items()},'rows':rows}
(D/'contact-owner-diagnostic.json').write_text(json.dumps(out,indent=2)+'\n');print('Actual new source-relative strict exact pairs by original fixed owner',sum(total.values()),total.most_common(25))
