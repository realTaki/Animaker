"""Source-only actual proper pair census, full source context and exact scalar parity."""
from qualify import *
from equivalent_batched_crossing import exact_batch,collect
from strict_crossing_gate import exact,candidates
def main():
 s=Source();t=time.monotonic()
 chosen=np.zeros(len(s.F),bool);chosen[np.linspace(0,len(s.F)-1,128,dtype=int)]=True
 p=s.posed(s.moves(s.duration*DEV[0]))[0][s.ix]
 a=exact(p,s.F,chosen);b=exact_batch(p,s.F,chosen)
 def as_set(a):return set(map(tuple,a))
 ac=candidates(p,s.F,chosen);bc=collect(p,s.F,chosen)
 assert as_set(a)==as_set(b) and as_set(ac)==as_set(bc)
 rows=[];allch=np.ones(len(s.F),bool);affected=(s.hw[s.ix]>0)[s.F].any(1)
 for ph in DEV:
   p=s.posed(s.moves(s.duration*ph))[0][s.ix];pairs=exact_batch(p,s.F,allch);sel=affected[pairs].any(1)
   rest=s.P[s.F];cur=p[s.F]
   ar=lambda x:np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)
   ratio=ar(cur)/ar(rest);assert np.isfinite(ratio).all()
   rows.append({'phase':ph,'actual_full_source_strict_proper_count':len(pairs),'actual_helper_incident_strict_count':int(sel.sum()),'actual_full_source_min_area_ratio':float(ratio.min()),'actual_helper_incident_min_area_ratio':float(ratio[affected].min()),'actual_helper_incident_area_ratio_lt25_count':int((ratio[affected]<.25).sum())})
   if time.monotonic()-t>60:raise RuntimeError('source qualification timeout 60s')
 out={'source_scalar_subset_128_candidate_pair_count':len(as_set(ac)),'source_scalar_subset_proper_count':len(as_set(a)),'exact_set_match':True,'actual_helper_incident_faces':int(affected.sum()),'rows':rows,'elapsed_s':time.monotonic()-t}
 (D/'source-contacts.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
