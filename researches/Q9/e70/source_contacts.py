from scout import *
from physical import proper,values,gate
from strict_crossing_gate import candidates,exact
def main():
 g=PosedGLB(SRC);p={p.name:p for p in g.parts(clip=CLIP,time=.20*g.clip_length(CLIP))};data=values(p);q=data['Torso/0'];sel=np.zeros(len(q['F']),bool);sel[np.flatnonzero(q['sel'])[::max(1,int(q['sel'].sum()/128))][:128]]=True
 a=candidates(q['P'],q['F'],sel);b=gate.collect(q['P'],q['F'],sel);x=exact(q['P'],q['F'],sel);y=gate.exact_batch(q['P'],q['F'],sel);assert set(map(tuple,a))==set(map(tuple,b))and set(map(tuple,x))==set(map(tuple,y))
 t=time.monotonic();pairs,meta=proper(p);out={'source_dev_phase':.20,'actual_same_source_subset_count':int(sel.sum()),'source_subset_candidate_pairs':len(a),'source_subset_proper_pairs':len(x),'exact_subset_parity':True,'full_actual_selected_context_proper_by_owner':{k:len(v)for k,v in pairs.items()},'full_source_proper_elapsed_s':time.monotonic()-t,'source_context':meta};(D/'source-contact-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
