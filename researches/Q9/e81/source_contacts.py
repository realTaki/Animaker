from qualify import *
from physical import proper,values,gate
from strict_crossing_gate import candidates,exact
def main():
 g=PosedGLB(T);ph=.25;t=g.clip_length(TARGET_CONTEXT)*ph;p={x.name:x for x in g.parts(clip=TARGET_CONTEXT,time=t)};v=values(p)['skin.shared-body-field/0'];sel=np.zeros(len(v['F']),bool);i=np.flatnonzero(v['sel']);sel[i[np.linspace(0,len(i)-1,128,dtype=int)]]=True
 a=candidates(v['P'],v['F'],sel);b=gate.collect(v['P'],v['F'],sel);x=exact(v['P'],v['F'],sel);y=gate.exact_batch(v['P'],v['F'],sel);assert set(map(tuple,a))==set(map(tuple,b))and set(map(tuple,x))==set(map(tuple,y))
 t=time.monotonic();pp,meta=proper(p);out={'source_actual_target_context_phase':ph,'source_actual_target_context_clip':TARGET_CONTEXT,'source_scalar_subset_actual_candidate_count':len(a),'source_scalar_subset_actual_proper_count':len(x),'exact_pair_parity':True,'actual_full_affected_source_context_counts':{k:len(x)for k,x in pp.items()},'actual_full_source_context_total_proper':sum(len(x)for x in pp.values()),'actual_target_source_context_elapsed_s':time.monotonic()-t,'source_context':meta};(D/'source-contact-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
