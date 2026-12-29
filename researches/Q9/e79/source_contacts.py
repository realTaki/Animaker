from qualify import *
from physical import proper,values,gate
from strict_crossing_gate import candidates,exact
def main():
 g=PosedGLB(SRC);c,ph=TRAIN[0];p={p.name:p for p in g.parts(clip=c,time=ph*g.clip_length(c))};v=values(p)['Torso/0'];sel=np.zeros(len(v['F']),bool);ids=np.flatnonzero(v['sel']);sel[ids[np.linspace(0,len(ids)-1,128,dtype=int)]]=True
 a=candidates(v['P'],v['F'],sel);b=gate.collect(v['P'],v['F'],sel);x=exact(v['P'],v['F'],sel);y=gate.exact_batch(v['P'],v['F'],sel);assert set(map(tuple,a))==set(map(tuple,b))and set(map(tuple,x))==set(map(tuple,y))
 t=time.monotonic();pp,meta=proper(p);r={'source_actual_dev_clip':c,'phase':ph,'actual_scalar_candidate_count':len(a),'actual_scalar_proper_count':len(x),'exact_subset_pair_parity':True,'source_actual_full_affected_context_counts':{k:len(x)for k,x in pp.items()},'source_full_contact_elapsed_s':time.monotonic()-t,'source_context':meta}
 (D/'source-contact-qualification.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
