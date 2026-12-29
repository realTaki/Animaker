from pathlib import Path
import nbformat as nf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import os
D=Path(__file__).resolve().parent/'handoff'
n=nf.v4.new_notebook(cells=[nf.v4.new_markdown_cell((D/'README.md').read_text()),nf.v4.new_code_cell("""import json
from pathlib import Path
r=json.loads(Path('result-source-safe.json').read_text())
a=r['actual_cpu_flow']; f=r['actual_upstream_field'];g=r['actual_guide_stop']
print(f"Actual 192-frame start pixels: {a['initial_pixels']:,}; qualified ray points: {a['accepted_points']:,} ({a['accepted_points']/a['initial_pixels']:.2%})")
print(f"Exact original CPU DIS wall {a['flow_seconds']:.2f}s; actual guarded ray solve {a['ray_seconds']:.2f}s; retained field points {f['cleaned_cloud_points']:,}")
print(f"Raw first rail lift {g['first_rail_actual_raw_supported']}/30 vs predeclared {g['each_required']}/30; second rail support-only diagnostic {g['second_rail_raw_count_only_diagnostic']}/30")
print(f"Candidate GLB count {g['candidate_GLTF']}; held evaluation count {g['held_geometry_evaluation_count']}. STOP before geometry comparison.")"""),nf.v4.new_code_cell("""from matplotlib import pyplot as plt
fig,ax=plt.subplots(figsize=(6,3))
vals=[r['actual_guide_stop']['first_rail_actual_raw_supported']/30,r['actual_guide_stop']['second_rail_raw_count_only_diagnostic']/30]
ax.bar(['First actual lift','Second raw query only'],vals,color=['#366e91','#8a9ab0'])
ax.axhline(.8,color='#ab3b44',ls='--',label='Frozen 80% qualification')
ax.set_ylim(0,1); ax.set_ylabel('Raw local support fraction');ax.legend(loc='upper left',frameon=False);ax.set_title('Actual local rail support (no mesh fit)')
plt.tight_layout()
plt.savefig('coverage-scalar.png',dpi=145)
from IPython.display import Image,display
display(Image(filename='coverage-scalar.png'))
plt.close(fig)""")])
old=os.getcwd();os.chdir(D);shell=InteractiveShell.instance()
for i,cell in enumerate(n.cells[1:],1):
 with capture_output() as c:res=shell.run_cell(cell.source)
 assert res.success
 outputs=[]
 if c.stdout:outputs.append(nf.v4.new_output('stream',name='stdout',text=c.stdout))
 if c.stderr:outputs.append(nf.v4.new_output('stream',name='stderr',text=c.stderr))
 for o in c.outputs:outputs.append(nf.v4.new_output('display_data',data=o.data,metadata=o.metadata))
 cell.outputs=outputs;cell.execution_count=i
os.chdir(old);n.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}};nf.validate(n);nf.write(n,D/'experiment.ipynb')
