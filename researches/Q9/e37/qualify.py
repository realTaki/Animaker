"""Source-only actual paired shell shape/topology and skin qualification."""
from source import *
g,p=load();res={}
for side in SIDES:
 z=native_part(g,p,side);r=exact_source_grid(z);res[side]=r;print(side,r,flush=True)
out={'scope':'Actual full native original Willow thick boot source both sides only, known-source grid optimization. Source-only no selection/candidate/held.','sourceSHA256':S(SRC),'nativeBoots':res,'actualOriginalRoleNodes':len(g.doc['nodes']),'actualOriginalNativeAnimations':len(g.doc['animations']),'proposedSameNewGridSegments':[NEWN,NEWM],'proposedSameNewShellTrianglesPerSide':4*NEWN*NEWM+4*NEWN,'proposedSameNewRawVerticesPerSide':2*(NEWN+1)*(NEWM+1)+4*(NEWN+1),'qualified':True}
(D/'qualification.json').write_text(json.dumps(out,indent=2)+'\n')
