from pathlib import Path
import nbformat as nf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import os
D=Path(__file__).resolve().parent/'handoff'
n=nf.v4.new_notebook(cells=[nf.v4.new_markdown_cell((D/'README.md').read_text()),nf.v4.new_code_cell("""import json
from pathlib import Path
r=json.loads(Path('result-source-safe.json').read_text())
for a in r['rails']:
    print(f"Rail {a['rail']+1}: direct {a['direct']}/30; added interval {a['added_interval']}; combined {a['combined']}/30; unknown {a['unknown']}; direct estimates conflicting with at least one observed cone {a['direct_outside_tol_any_view']}/{a['direct']}.")
print("Tip bridge:",r['original_tip_bridge'])
print(f"{r['actual_192_train_cones']} true observed cones; {r['actual_ray_grid_samples']:,} ray samples, {r['feasible_samples']:,} feasible; actual {r['seconds']:.2f}s.")
print("Qualification STOP; no A/B or held acquisition.")"""),nf.v4.new_code_cell("""from matplotlib import pyplot as plt
fig,ax=plt.subplots(figsize=(6,3.3))
v=[a['direct'] for a in r['rails']];w=[a['added_interval'] for a in r['rails']]
ax.bar(['Rail 1','Rail 2'],v,color='#366e91',label='Direct flow support');ax.bar(['Rail 1','Rail 2'],w,bottom=v,color='#50a18b',label='Added narrow feasible interval')
ax.axhline(24,color='#ab3b44',ls='--',label='Frozen required 24/30')
ax.set_ylim(0,30);ax.set_ylabel('Actual qualified stations');ax.legend(loc='upper left',frameon=False);ax.set_title('Observed silhouette interval augmentation')
plt.tight_layout();plt.savefig('interval-coverage-scalar.png',dpi=145)
from IPython.display import Image,display
display(Image(filename='interval-coverage-scalar.png'));plt.close(fig)""")])
old=os.getcwd();os.chdir(D);shell=InteractiveShell.instance()
for i,cell in enumerate(n.cells[1:],1):
 with capture_output() as c:res=shell.run_cell(cell.source)
 assert res.success
 o=[]
 if c.stdout:o.append(nf.v4.new_output('stream',name='stdout',text=c.stdout))
 if c.stderr:o.append(nf.v4.new_output('stream',name='stderr',text=c.stderr))
 for p in c.outputs:o.append(nf.v4.new_output('display_data',data=p.data,metadata=p.metadata))
 cell.outputs=o;cell.execution_count=i
os.chdir(old);n.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}};nf.validate(n);nf.write(n,D/'experiment.ipynb')
