"""Make the only summary chart from the frozen, actual aggregate (no refitting)."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--result',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
r=json.loads(a.result.read_text());roles=['pilot','manju','willow'];rows=[(k,i,v) for k in roles for i,v in enumerate(r['roles'][k]['views'])];labs=[k.capitalize()+'\n'+f"{v['estimated_yaw_deg']:+.0f}°" for k,i,v in rows];x=np.arange(len(rows))
fig,axes=plt.subplots(3,1,figsize=(13,9),constrained_layout=True)
colors=['#347e94','#d47d4f']
ax=axes[0];ax.bar(x-.18,[v['smooth']['direction_median_angle_deg'] for k,i,v in rows],.35,color=colors[0],label='Smooth skin');ax.bar(x+.18,[v['eye_region']['direction_median_angle_deg'] for k,i,v in rows],.35,color=colors[1],label='Optical region')
ax.axhline(90,color='#aa3645',ls='--',lw=1.2,label='90° = orthogonal gradient');ax.set_ylabel('Median direction difference (degrees)');ax.set_title('Independent generated normal vs depth gradients: optical disagreement, especially profiles');ax.set_xticks(x,labs);ax.legend(ncol=3,loc='upper left')
ax=axes[1];ax.bar(x-.31,[v['contour_normal']['upper_raw'] for k,i,v in rows],.20,color='#a6cad1',label='Normal raw skull');ax.bar(x-.10,[v['contour_normal']['upper_aligned'] for k,i,v in rows],.20,color=colors[0],label='Normal aligned');ax.bar(x+.11,[v['contour_depth']['upper_raw'] for k,i,v in rows],.20,color='#f3c2a1',label='Depth raw skull');ax.bar(x+.32,[v['contour_depth']['upper_aligned'] for k,i,v in rows],.20,color=colors[1],label='Depth aligned')
ax.set_ylim(0,1.08);ax.set_ylabel('Upper skull silhouette IoU');ax.set_xticks(x,labs);ax.set_title('A coarse skull silhouette can align even when local cues disagree');ax.legend(ncol=4,loc='lower right',fontsize=9)
ax=axes[2];ax.bar(x-.18,[100*v['normal_raw']['unit_090_110_fraction'] for k,i,v in rows],.35,color='#607ca2',label='Raw normal length within ±10%');ax.bar(x+.18,[100*v['normal_raw']['unit_075_125_fraction'] for k,i,v in rows],.35,color='#a9becf',label='Raw length within ±25%')
ax.set_ylim(0,108);ax.set_ylabel('Actual native foreground %');ax.set_xticks(x,labs);ax.set_title('Normal RGB encoding: normalize and confidence-gate before attempting integration');ax.legend(ncol=2,loc='lower right')
fig.savefig(a.out,dpi=140);plt.close(fig)
