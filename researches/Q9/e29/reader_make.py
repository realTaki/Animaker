"""One reader notebook; executes frozen scalar and image receipts only, no fitting."""
from pathlib import Path
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent
nb=nbf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
nb.cells=[
md('# Q9/e29 • Real native Willow mantle dynamics\n**Original clean-start qualification STOP; one separately approved source-relative comparison 3/8, reject.** Real authored clip is the design baseline, not a measured physical ground truth. No new cloth implementation accepted.'),
code("""import json
from pathlib import Path
import hashlib
from IPython.display import Image,display
import matplotlib.pyplot as plt
D=Path.cwd()
r=json.loads((D/'RESULT.json').read_text())
e=json.loads((D/'evaluation-result.json').read_text())
s=json.loads((D/'solver-receipt.json').read_text())
q=json.loads((D/'actual-start-source-qualification.json').read_text())
print('Exact native source:',r['source_sha256'])
print('Exact native candidate:',r['candidate_sha256'])
print('Start qualification:',r['source_qualification_clean_start'])
print(json.dumps(q,indent=2))"""),
md('## Source-only qualification\nActual original closed mantle and authored material-owned trim support. Source clean-start qualification did not pass. Separate subsequent protocol deliberately retained the t=.60 source inherited hand30. This is not a cleaned simulation start.'),
code("""display(Image(filename='actual-source-cloth-anchor-board.png',width=1050))"""),
md('## One preregistered actual comparison\nA: intact original native motion. B: one actual anchor/context-only 612-midvertex XPBD-style thin-shell prototype, 264 fixed60 Hz steps. Actual original target free future positions excluded from fit; original known body/context and anchor tracks used. Native skin inverse encodes independent simulated actual world positions; all original geometry/accessor/rig/animation/channel buffers preserved. Exact frozen protocol and implementation correction files attached.'),
code("""for k,v in r['primary_source_relative_strict_gates'].items():
    print(('PASS' if v else 'FAIL'),k)
print(f"Overall {r['passing']}/{r['total']}: {r['verdict']}")
for k in ('source_driver_seconds','solver_seconds','native_export_seconds','actual_geometry_evaluation_seconds','source_native_bytes','candidate_native_bytes','stock_actual_readback_samples','stock_actual_readback_max_mm'):
    print(k, r[k])
print('A/B original/additive native clip tracks:',r['native_clip_tracks'])
print('Actual source material attachment support transport:',r['owned_bary_attachment_offset_change_mm_p95_max'],'mm p95/max')"""),
md('## Actual fixed-camera source-relative geometry and contacts\nProper source-relative triangle occurrences count actual selected physical faces against all215 native owners, source-known trim counted separately; no tangent/coplanar/continuous guarantee. Nine preregistered held frames plus start/end regression. Original source inherited contacts remain visible in A.'),
code("""held=[f for f in e['frames'] if f['fresh_held']]
t=[f['time_s'] for f in held]
fig,ax=plt.subplots(1,2,figsize=(11,3.4),layout='constrained')
for k,name in enumerate(('nonbonded','owned')):
    for arm,col in [('A','#3c7581'),('B','#b44246')]:
        ax[k].plot(t,[f[f'{name}_{arm}'] for f in held],'-o',label=arm,color=col)
    ax[k].set(title=name+' proper pair occurrences',xlabel='Held time (s)',ylabel='Actual occurrences')
    ax[k].legend()
import io
bio=io.BytesIO();fig.savefig(bio,format="png",dpi=130);display(Image(data=bio.getvalue()));plt.close(fig)
for k in ('fresh_held_nonbonded_A_B','fresh_held_nonbonded_new_B','fresh_held_owned_A_B','fresh_held_owned_new_B','hard_mm_max','soft_mm_rms_max','edge_strain_p95_max','min_shell_actual_area_ratio','motion_ratio','held_lower_mask_mean_min','last_0_30s_velocity_RMS_m_s','native_halfway_max_mm'):
    print(k,r[k])"""),
code("""display(Image(filename='actual-native-geometry-board.jpg',width=1160))"""),
md('## Real ordinary native render\nBoth ordinary source A and B native GLB clips were loaded using unmodified Three.js r179 GLTFLoader. Matched four views and exact time at each A/B pair. B at 1.367s visibly stretches/flips its mantle. Contact failures are not a cosmetic-only mismatch. Near final static improvement does not erase physical/design failures at earlier held states.'),
code("""display(Image(filename='actual-stock-board.jpg',width=1020))
print('Actual visible and physical diagnosis:')
print(json.dumps(r['diagnosis'],indent=2))"""),
md('## Conclusion\nExact original accessors, source-owned relative offset transport and actual native vertex cache readback are useful separately. The fixed midsurface, projection-limited B fails actual stretch/area/source motion and novel intersections, even though it settles. This is a rejection of this one prototype, not proof against cloth dynamics. A source-relative original authored clip cannot prove real cloth physics. This reader only evaluates existing receipts and actual images; no new simulation or model fit. Raw GLBs/private native source data not distributed; exact original and reproduced artifact digests retained.')
]
p=D/'experiment.ipynb';shell=InteractiveShell.instance()
i=0
for c in nb.cells:
 if c.cell_type!='code':continue
 i+=1
 with capture_output(stdout=True,stderr=True,display=True) as cap:rr=shell.run_cell(c.source,store_history=False)
 assert not rr.error_before_exec and not rr.error_in_exec
 c.execution_count=i;c.outputs=[]
 if cap.stdout:c.outputs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:c.outputs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
 for x in cap.outputs:c.outputs.append(nbf.v4.new_output('display_data',data=x.data,metadata=x.metadata))
nb.metadata['reader_execution']='Actual local in-process IPython scalar/image readback; no fit or simulation.'
nbf.write(nb,p);nbf.validate(nbf.read(p,as_version=4))
print('Executed reader:',len(nb.cells),'cells;',sum(c.cell_type=='code' for c in nb.cells),'code cells; SHA',__import__('hashlib').sha256(p.read_bytes()).hexdigest())
