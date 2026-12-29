from pathlib import Path
import nbformat as nf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import os
D=Path(__file__).resolve().parent/'handoff'
n=nf.v4.new_notebook(cells=[nf.v4.new_markdown_cell((D/'README.md').read_text()),nf.v4.new_code_cell("""import json
from pathlib import Path
r=json.loads(Path('result-source-safe.json').read_text())
f=r['shape_observations']; a=r['held']['source_and_arms']
print(f"Actual 192-view feasible voxels {f['observed_feasible_cells']:,}, observed span {f['observed_vertical_span_mm']:.1f}mm, old estimated points consistent with all cones {f['cloud_consistent_fraction']:.2%}")
for k in ['A','B']:
    s=a[k]['surface'];g=a[k]['gates']
    print(f"{k}: true bidirectional RMS {s['bidirectional_RMS_mm']:.3f}mm, held mean IoU {g['mean_IoU']:.5f}, depth RMS {g['mean_held_depth_RMS_mm']:.3f}mm, strict self {a[k]['strict_self']}, context {a[k]['strict_context_pairs']}, absolute gates {g['count']}/{g['total']}")
print(f"Source context {a['source']['strict_context_pairs']}; geometry relative gain {r['held']['comparison']['true_relative_bidirectional_RMS_gain']:.2%}; comparative strict {r['held']['comparison']['count']}/{r['held']['comparison']['total']} (reject).")"""),nf.v4.new_code_cell("""from matplotlib import pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(10.4,3.3))
a=r['held']['source_and_arms']
cols=['#8d9cb0','#3d9788']
axs[0].bar(['Ellipse A','Support B'],[a[k]['surface']['bidirectional_RMS_mm'] for k in ['A','B']],color=cols);axs[0].set_title('True shape RMS (mm)')
axs[1].bar(['Ellipse A','Support B'],[a[k]['gates']['mean_IoU'] for k in ['A','B']],color=cols);axs[1].axhline(.90,color='#b13e49',linestyle='--');axs[1].set_title('New held IoU');axs[1].set_ylim(0,1)
axs[2].bar(['Source','A','B'],[a[k]['strict_context_pairs'] for k in ['source','A','B']],color=['#b5b4af',*cols]);axs[2].set_title('Actual strict context pairs');axs[2].axhline(a['source']['strict_context_pairs'],color='#b13e49',linestyle='--')
fig.suptitle('Observed section-support improves shape; assembly contact gate fails')
plt.tight_layout();plt.savefig('comparison-scalar.png',dpi=150)
from IPython.display import Image,display
display(Image(filename='comparison-scalar.png'));plt.close(fig)""")])
old=os.getcwd();os.chdir(D);shell=InteractiveShell.instance()
for i,c in enumerate(n.cells[1:],1):
 with capture_output() as a:q=shell.run_cell(c.source)
 assert q.success;o=[]
 if a.stdout:o.append(nf.v4.new_output('stream',name='stdout',text=a.stdout))
 if a.stderr:o.append(nf.v4.new_output('stream',name='stderr',text=a.stderr))
 for p in a.outputs:o.append(nf.v4.new_output('display_data',data=p.data,metadata=p.metadata))
 c.outputs=o;c.execution_count=i
os.chdir(old);n.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}};nf.validate(n);nf.write(n,D/'experiment.ipynb')
