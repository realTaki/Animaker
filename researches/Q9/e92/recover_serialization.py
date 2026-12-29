"""Serialization-only recovery of actual completed stdout and original saved records. No geometry, subdivision or predicate/metric rerun."""
from pathlib import Path
import ast,json,re,hashlib,subprocess,numpy as np
D=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
subprocess.run(['sha256sum','-c','prospective-lock.sha256'],cwd=D,check=True)
subprocess.run(['sha256sum','-c','completed-first-run.sha256'],cwd=D,check=True)
source=(D/'diagnostic.py').read_text();tree=ast.parse(source);main=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='main')
# Evaluate exactly the original frozen gate expression on already-produced stdout row data.
same_expr=next(x.value for x in main.body if isinstance(x,ast.Assign)and isinstance(x.targets[0],ast.Name)and x.targets[0].id=='samegood')
gate_expr=next(x.value for x in main.body if isinstance(x,ast.Assign)and isinstance(x.targets[0],ast.Name)and x.targets[0].id=='gates')
num_cast=r'np\.(int64|float64)\(([-+0-9.eE]+)\)'
rows=[];conversions=[]
for line in (D/'diagnostic.log').read_text().splitlines():
    m=re.match(r'^(Willow-rest|Willow-1\.375s|Akane-rest) (\{.*\})$',line)
    if not m:continue
    def convert(a):
        kind,num=a.groups();conversions.append({'block':m.group(1),'type':kind,'literal':num})
        return num
    literal=re.sub(num_cast,convert,m.group(2))
    assert 'np.' not in literal
    r=ast.literal_eval(literal);assert r['block']==m.group(1);rows.append(r)
assert [x['block']for x in rows]==['Willow-rest','Willow-1.375s','Akane-rest']
assert len(conversions)==9 and sum(x['type']=='int64'for x in conversions)==6
ns={'rows':rows,'LINE_TOL_M':1e-7}
ns['samegood']=eval(compile(ast.Expression(same_expr),'<original samegood>','eval'),ns)
g=eval(compile(ast.Expression(gate_expr),'<original gates>','eval'),ns)
assert len(g)==7
# Exact source scope literal copied from the frozen diagnostic report expression.
scope='Three actual original hair-owner source surface blocks and shared native-edge midpoint retessellation of lower owner after original pose; exact same geometric piecewise planar surface audit. Parent interval union not globally unique severity, strict edge labels and geometry separately.'
result={'scope':scope,'blocks':rows,'gates':{k:bool(v)for k,v in g.items()},'pass_count':sum(g.values())}
assert not(D/'result.json').exists()
# Independent equality readback from existing frozen files; no new geometry or intersection metrics.
checks=[]
for r in rows:
    b=r['block'];x=np.load(D/'private'/f'{b}-parent.npz');z=np.load(D/'private'/f'{b}-diagnostic.npz');i=json.loads((D/'private'/f'{b}-parent-interval-receipt.json').read_text());o=i['original_parent_records'];nov=i['novel_parent_records']
    original={tuple(map(int,k))for k in x['original_pair']}
    child_parent={(int(z['parent'][a]),int(b))for a,b in z['child_pairs']}
    assert original=={(a['parent_a'],a['other_b'])for a in o}
    assert child_parent-original=={(a['parent_a'],a['other_b'])for a in nov}
    assert len(original)==len(o)==r['actual_source_parent_strict_pairs']
    assert len(z['child_pairs'])==r['actual_positive_child_strict_pairs']
    assert len(child_parent)==r['actual_mapped_unique_strict_parent_labels']
    assert len(original & child_parent)==r['actual_original_parent_labels_covered']
    assert len(nov)==r['actual_novel_parent_labels']
    assert int(z['child_qualified'].sum())==r['actual_child_segment_qualified_count']
    assert np.array_equal(z['pc'][:len(x['pa'])],x['pa'])
    assert np.array_equal(z['parent'],np.repeat(np.arange(len(x['fa'])),4))
    # Exactly reconcile already-recorded interval scalar sums/counts to emitted row literals.
    scalar=[('actual_strict_parent_interval_union_length_mm','actual_strict_child_interval_union_mm'),('actual_inclusive_parent_interval_union_length_mm','actual_inclusive_clipped_child_union_mm')]
    for output,key in scalar:assert sum(a[key]for a in o)==r[output]
    assert max(a['strict_missing_mm']for a in o)==r['actual_max_original_parent_strict_missing_mm']
    assert max(a['inclusive_missing_mm']for a in o)==r['actual_max_original_parent_inclusive_missing_mm']
    assert sum(a['strict_missing_mm']>1e-4 for a in o)==r['parents_with_strict_missing_gt_1e_4mm']
    assert sum(a['strict_missing_mm']>1e-4 and a['inclusive_missing_mm']<=1e-4 and a['actual_inclusive_intervals_in_nonstrict_children_mm']>0 for a in o)==r['actual_original_parent_missing_strict_but_inclusive_recovers']
    checks.append({'block':b,'exact_recorded_original_parent_ids':len(original),'exact_recorded_child_pair_ids':len(z['child_pairs']),'exact_mapped_parent_ids':len(child_parent),'exact_recorded_parent_interval_scalars_reconciled':6,'source_vertices_and_parent_index_arrays_equal':True})
dump(D/'result.json',result)
dump(D/'serialization-recovery-receipt.json',{'scope':'Only convert NumPy scalar literal wrappers already produced by original complete diagnostic to ordinary JSON numeric representation, preserve original stdout and failure traceback. Evaluate original frozen exact seven gate expression from original source AST over same rows; independent saved-record equality reconciliation; no new subdivision, strict predicate, candidate geometry or geometric metric computation.','original_first_run_log_sha256':sha(D/'diagnostic.log'),'original_lock_sha256':sha(D/'prospective-lock.sha256'),'completed_run_private_manifest_sha256':sha(D/'completed-first-run.sha256'),'literal_conversions':conversions,'original_gate_expression':ast.get_source_segment(source,gate_expr),'checks':checks,'actual_result_sha256':sha(D/'result.json')})
print('Recovered original scalar result',sha(D/'result.json'),g,flush=True)
