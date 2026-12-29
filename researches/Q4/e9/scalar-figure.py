from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).parent
x=json.loads((R/'receipts/evaluation.json').read_text())
a,b=(x['aggregate'][k] for k in ['A','B'])
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
fig.get_layout_engine().set(rect=(0,.055,1,.945))
fig.suptitle('Q4/e9 • Actual compatible-avatar oral transfer | scalar evidence only',fontweight='bold',fontsize=17)
for ax,key,title,unit in zip(axes.flat,['endpointMeanRMSMM','meanEligibleHeldOralIoU','meanCommonOralDepthMAEMM','newStrictPairOccurrences'],['Native endpoint mean RMS','Held visible oral mask IoU','Common visible depth error','Novel strict contact occurrences'],['mm','IoU (9/15 eligible)','mm','count over 12 states']):
 vals=[a[key],b[key]];bars=ax.bar(['A: global affine','B: local differential'],vals,color=['#347FAD','#D57D44'],width=.55)
 ax.set_title(title,fontweight='bold');ax.set_ylabel(unit);ax.set_ylim(0,1.08 if 'IoU' in key else max(vals)*1.23)
 ax.bar_label(bars,labels=[f'{v:.4f}' if v<10 else str(v) for v in vals],padding=4)
 ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.text(.5,.018,'Both 4/6 absolute gates • B 3/5 relative • identical 32 rim groups; zero seam gap • physical scope rejected',ha='center',fontsize=10)
fig.savefig(R/'scalar-comparison.png',dpi=150,bbox_inches='tight');plt.close(fig)
