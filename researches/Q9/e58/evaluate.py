"""Exact native original posed strict references and independently selected true labels, after frozen rank receipt; no refit."""
from common import *
from strict_crossing_gate import penetrating

def exact_positive(P,F,b):
 t=P[F];A=t[b[:,0]];B=t[b[:,1]];return penetrating(A,B)|penetrating(B,A)
def key(b):return (b[:,0].astype(np.int64)<<32)|b[:,1].astype(np.int64)
def div(n,d):return float(n/d) if d else None
def agg(rows,mask):
 out={}
 for arm in 'AB':
  d=sum(r[mask+'_positive'] for r in rows);n=sum(r['methods'][arm][mask+'_found'] for r in rows);out[arm]={'found':n,'true':d,'recall':div(n,d)}
 return out

def main():
 assert not (D/'result-private.json').exists();q=json.loads((D/'qualification.json').read_text());s=json.loads((D/'rank-receipt.json').read_text());assert q['qualified'] and s['held_labels_read'] is False and s['source_input_sha256']==q['private_source_input_sha256']==sha(D/'private/source-input.npz') and s['qualification_sha256']==sha(D/'qualification.json') and s['rank_npz_sha256']==sha(D/'private/rank-output.npz');assert (D/'rank-freeze.sha256').exists()
 d=np.load(D/'private/source-input.npz');r=np.load(D/'private/rank-output.npz');F=d['F'];owner=d['owner'];rest=d['P_rest'];restids={};refrest={};results={};rows=[]
 for k in OWNERS:
  b=candidates(rest,F,owner==k);lab=exact_positive(rest,F,b);restids[k]=key(b[lab]); expected={1:(15903,1479),3:(35337,3263)}[k];assert (len(b),int(lab.sum()))==expected;refrest[str(k)]={'broadphase_count':len(b),'true_strict_count':int(lab.sum()),'stable_ids_sha256':digest(restids[k])}
 for x,rs in zip(q['blocks'],s['blocks']):
  state,k=x['pose'],x['owner'];assert (state,k)==(rs['pose'],rs['owner']);b=d[f'b_{state}_{k}'];P=d['P_'+state];assert digest(b)==x['broadphase_sha256'];masks={};method={}
  for a in 'AB':
   sel=r[f'{state}_{k}_{a}'];assert len(sel)==len(np.unique(sel))==BUDGET and digest(sel)==rs['methods'][a]['selected_index_sha256'] and digest(b[sel])==rs['methods'][a]['selected_pair_sha256'];m,tm=timed(lambda:exact_positive(P,F,b[sel]));masks[a]=(sel,m,tm)
  # Independent exhaustive exact labels once after both limited exact checks; not used to rank or repair.
  y,fulltm=timed(lambda:exact_positive(P,F,b));novel=y&~np.isin(key(b),restids[k]);internal=y&(owner[b[:,0]]==k)&(owner[b[:,1]]==k);external=y&~internal;inherited=y&~novel
  e=P[F];edge=np.linalg.norm(np.roll(e,-1,axis=1)-e,axis=2).max(1);longmax=np.maximum(edge[b[:,0]],edge[b[:,1]]);q75=float(np.quantile(longmax[y],.75));long=y&(longmax>=q75)
  truth={'all':y,'novel':novel,'internal':internal,'external':external,'inherited':inherited,'longest_quartile':long}
  row={'pose':state,'owner':k,'full_candidate_pairs':len(b),'budget_each':BUDGET,'exact_pair_ids_sha256':digest(b[y]),'new_pair_ids_sha256':digest(b[novel]),'broadphase_time':x['broadphase_time'],'exhaustive_strict_check_time':fulltm,'longest_quartile_edge_threshold_mm':1000*q75,**{f'{j}_positive':int(a.sum())for j,a in truth.items()}}
  for a in 'AB':
   sel,mm,tm=masks[a];assert np.array_equal(y[sel],mm)
   results[f'{state}_{k}_{a}_selected_truth']=mm
   obj={'rank_time':rs['methods'][a]['rank_cpu_wall'],'selected_strict_check_time':tm,'precision':div(int(mm.sum()),BUDGET)}
   for j,z in truth.items():
    n=int(z[sel].sum());obj[j+'_found']=n;obj[j+'_missed']=int(z.sum())-n;obj[j+'_recall']=div(n,int(z.sum()))
   method[a]=obj
  row['methods']=method;rows.append(row);results[f'{state}_{k}_full_truth']=y;results[f'{state}_{k}_novel_truth']=novel;print(row,flush=True)
 macro={a:float(np.mean([r['methods'][a]['all_recall'] for r in rows]))for a in 'AB'};block_delta=[r['methods']['B']['all_recall']-r['methods']['A']['all_recall'] for r in rows]
 totals={k:agg(rows,k) for k in ['all','novel','internal','external','inherited','longest_quartile']};perowner={str(k):{j:agg([r for r in rows if r['owner']==k],j) for j in ['all','novel','internal','external','inherited','longest_quartile']}for k in OWNERS}
 times={};
 for unit in ['cpu_s','wall_s']:
  broad=sum(r['broadphase_time'][unit] for r in rows);full=sum(r['exhaustive_strict_check_time'][unit] for r in rows);t={'common_broadphase':broad,'exhaustive_strict_verification':full,'exhaustive_total':broad+full};
  for a in 'AB':
   rank=sum(r['methods'][a]['rank_time'][unit] for r in rows);verify=sum(r['methods'][a]['selected_strict_check_time'][unit] for r in rows);t[a]={'rank':rank,'selected_verification':verify,'total':broad+rank+verify,'total_over_exhaustive':(broad+rank+verify)/(broad+full),'postbroadphase_over_full':(rank+verify)/full}
  times[unit]=t
 gd={'G1_integrity_equal_budget_exact_reference':True,'G2_actual_denominator':all(r['all_positive']>=100 for r in rows)and totals['novel']['A']['true']>=100 and all(perowner[str(k)]['novel']['A']['true']>=25 for k in OWNERS),'G3_equal_block_all_recall_plus10pp':macro['B']-macro['A']>=.10,'G4_every_block_noninferior_2pp':min(block_delta)>=-.02,'G5_novel_recall_plus5pp_owners_noninferior2pp':False,'G6_cpu_not_slower_than_exhaustive':times['cpu_s']['B']['total']<=times['cpu_s']['exhaustive_total']}
 if gd['G2_actual_denominator']:
  gd['G5_novel_recall_plus5pp_owners_noninferior2pp']=totals['novel']['B']['recall']-totals['novel']['A']['recall']>=.05 and all(perowner[str(k)]['novel']['B']['recall']-perowner[str(k)]['novel']['A']['recall']>=-.02 for k in OWNERS)
 result={'scope':'Actual untouched CC0 Akane original 3 diagnostic native poses x2 owners, no authored source clip or geometry creation. Actual stable contact pair occurrences by block; not unique temporal events. No threshold retuning.', 'qualification_sha256':sha(D/'qualification.json'),'rank_freeze_sha256':sha(D/'rank-freeze.sha256'),'rank_receipt_sha256':sha(D/'rank-receipt.json'),'original_rest_reference':refrest,'blocks':rows,'equal_block_all_recall':macro,'equal_block_all_recall_delta_pp':100*(macro['B']-macro['A']),'worst_block_delta_pp':100*min(block_delta),'pooled_contact_occurrences':totals,'per_owner_contact_occurrences':perowner,'timing':times,'native_exact_full_count_total':sum(x['full_candidate_pairs']for x in rows),'exact_check_count_each_arm':len(rows)*BUDGET,'gates':gd,'passed':all(gd.values())}
 np.savez_compressed(D/'private/exact-labels.npz',**results);result['private_exact_truth_sha256']=sha(D/'private/exact-labels.npz');dump(D/'result-private.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
