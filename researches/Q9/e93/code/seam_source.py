"""Known neutral-only exact local coincident position and original digit field membership."""
from model import *
a=raw();g=load(a,target=False);q=json.loads((D/'neutral-qualification.json').read_text());assert attrs(g)==q['actualOriginalNativeAttrs'];P=g['P'];F=g['T'];loc=P[:,0]>WRIST[0];groups,meta,skin=memberships(g);assert meta.keys()==q['actualKnownDigitSourceMetadata'].keys()
e=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]));n,cc=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(P),len(P))),directed=False)
d=collections.defaultdict(list)
for i in np.flatnonzero(loc):d[(int(cc[i]),P[i].tobytes())].append(int(i))
du=[v for v in d.values()if len(v)>1];W=np.stack(list(groups.values())).T
v=max([float(np.max(np.ptp(W[x],axis=0)))for x in du],default=0.)
r={'actualKnownSourceAttrsExact':True,'actualOriginalRawConnectedComponents':int(n),'actualSameOwnerExactCoincidentLocalGroups':du,'originalKnownCoincidentGroupCount':len(du),'originalKnownCoincidentRows':sum(map(len,du)),'maxCoincidentKnownDigitMembershipDifference':v,'actualCommunalOriginalLocalT':int(loc[F].any(1).sum()),'actualKnownDominantDigitV':{k:int((groups[k][loc]>.5).sum())for k in DIGITS},'scope':'Actual known neutral only original indexed component and exact raw position tuples. No target field or rerender; same source known weight-derived geometric ownership.'}
assert len(du)==15 and v==0.;wr(D/'neutral-seam-qualification.json',r);print(hf(D/'neutral-seam-qualification.json'),r)
