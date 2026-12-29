"""Actual source-relative strict raw face identities; same topology, selected moving face union.
All source potential intersecting context retained, not a continuous certification."""
from q8_source import *
from strict_crossing_gate import exact as canonical_exact
from radius_bucket_contacts import radius_bucket_exact
class Physical:
 def __init__(self,n):
  self.n=n;P=n.P;B=n.B;F=n.F;sel=n.changed_faces
  lo=P+np.minimum(B,0).sum(0);hi=P+np.maximum(B,0).sum(0)
  tlo=lo[F].min(1);thi=hi[F].max(1);box_lo=tlo[sel].min(0);box_hi=thi[sel].max(0)
  eligible=sel|((tlo<=box_hi+1e-12)&(thi>=box_lo-1e-12)).all(1)
  self.ids=np.flatnonzero(eligible);self.F=F[self.ids];self.selected=sel[self.ids]
  self.all_selected=np.flatnonzero(sel);assert self.selected.sum()==sel.sum()and self.selected.any()
 def exact(self,P):
  a=radius_bucket_exact(P,self.F,self.selected)
  original=self.ids[a];return set(map(tuple,original.tolist()))
 def degenerate(self,P):
  p=P[self.n.F[self.all_selected]];area=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)/2
  return set(self.all_selected[area<=1e-12].tolist())
 def qualify(self):
  p=self.n.P;ch=np.zeros(len(self.F),bool);idx=np.flatnonzero(self.selected);ch[idx[np.linspace(0,len(idx)-1,128,dtype=int)]]=True
  a=radius_bucket_exact(p,self.F,ch);b=canonical_exact(p,self.F,ch);assert np.array_equal(a,b)
  t=time.monotonic();full=self.exact(p);dt=time.monotonic()-t
  return {'scope':'Source neutral exact physical viability, no candidate or held. Raw original face IDs, changed-face union, bounded stable source context.','context_original_triangles':len(self.F),'affected_original_triangles':int(self.selected.sum()),'canonical_subset_faces':int(ch.sum()),'actual_canonical_subset_exact_pair_count':len(a),'canonical_exact_subset_parity':True,'actual_source_neutral_inherited_pairs':len(full),'actual_source_neutral_deg_triangles':len(self.degenerate(p)),'source_neutral_physical_seconds':dt,'qualified':dt<=8.0}
if __name__=='__main__':
 n=Native();p=Physical(n);r=p.qualify();write(D/'source-physical-preflight.json',r);print(json.dumps(r,indent=2),flush=True)
