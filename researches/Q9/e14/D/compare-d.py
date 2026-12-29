"""Same evaluator result values; prelocked comparison of D with C plus A/B context."""
import json,sys
from pathlib import Path
D=Path(__file__).resolve().parent;A=Path(sys.argv[1]);C=Path(sys.argv[2]);d=json.load(open(D/'evaluation/result.json'));c=json.load(open(C/'evaluation/result.json'));a=json.load(open(A/'evaluation/result.json'))
g=d['gates'];old=c['gates'];gain=1-g['all_state_mean_RMS_mm']/old['all_state_mean_RMS_mm']
q={'ratio_RMS_gain_vs_C':gain,'criteria':{'at_least_10pct_RMS_gain':gain>=.1,'mean_held_contour_not_worse':g['mean_held_contour_px']<=old['mean_held_contour_px'],'no_new_absolute_physical_failures':all(g['criteria'][k] or not old['criteria'][k]for k in ['same_final_budget','physical_safe','cuff_exact'])},'absolute_8':g['numeric_pass'],'A':a['gates']['A'],'B':a['gates']['B'],'C':old,'D':g}
q['comparison_all_pass']=all(q['criteria'].values());q['qualified_numeric']=q['absolute_8'] and q['comparison_all_pass'];(D/'evaluation/comparison.json').write_text(json.dumps(q,indent=2,allow_nan=False)+'\n');print(q,flush=True)
