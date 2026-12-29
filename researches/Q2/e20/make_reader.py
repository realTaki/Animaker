"""Execute frozen reader cells in-process on PHX, without opening network/socket kernel ports."""
from pathlib import Path
import os,nbformat as n
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
D=Path(__file__).resolve().parent;H=D/'handoff'
cells=[
n.v4.new_markdown_cell('# Q2/e20 — Native authored anime expression inverse\n\n**Mixed evidence, final reject:** source-assisted local pixels improve real geometry/held appearance but do not uniquely recover native artist parameters or physical attachments. Actual CC0 Akane original author F01_JITO and F02_smile poses, same native identity; see README and frozen protocol.'),
n.v4.new_code_cell("from pathlib import Path\nimport json, hashlib\nfrom IPython.display import display, Image\nP=Path('.')\nread=lambda s:json.loads((P/s).read_text())\nsha=lambda p:hashlib.sha256((P/p).read_bytes()).hexdigest()\nr=read('results/evaluation.json'); f=read('results/candidate-freeze.json');o=read('observations/observation-lock.json')\nassert r['actualCandidateFreezeSHA']==sha('results/candidate-freeze.json')\nassert f['actualSourceObservationLockSHA']==sha('observations/observation-lock.json')\nassert o['protocolSHA']==sha('protocol.md')\nassert all(sha('results/'+k)==v for k,v in r['boards'].items())\nfor case, views in o['observations'].items():\n for yaw, fs in views.items():\n  for k,q in fs.items():\n   v=q if k=='rgbSHA' else q['sha256']; key='rgb' if k=='rgbSHA' else k\n   assert sha(f'observations/{case}-{yaw}-{key}.png')==v\nprint('Actual frozen source observations, coefficients, original protocol and two image hashes verified.')\nprint('Native source:', r['actualSourceNativeFBXSHA'])"),
n.v4.new_markdown_cell('## Measured visibility and parameter identifiability\nKnown source-assisted winner-pixel observations: two training axes, same native source basis; zero target iris visibility can mean real closure or hidden/changed iris. No target true positions or actual author coefficients accessed by fitter.'),
n.v4.new_code_cell("for q in f['cases']:\n a=q['neutralDataJacobian']; b=q['finalDataJacobian']\n print(q['case'], q['arm'], 'neutral numeric/effective rank',a['numericalRankRelative1e-5'],a['effectiveRankAt0_1StepAnd0_1NormalizedPx'],'final effective',b['effectiveRankAt0_1StepAnd0_1NormalizedPx'],'actual calls',q['fitRenderPairs'],'seconds',round(q['runtimeSec'],2))\n print('  initial singular values', [round(v,3) for v in a['singularValues']])"),
n.v4.new_code_cell("for q in r['cases']:\n print(q['case'], q['actualNativeAuthorClipPath'].split('/')[-1],dict((k,v) for k,v in zip(q['coefficientOrder'],q['actualTruthWeights']) if v))\n for name,m in q['models'].items():\n  print(name,'RMS mm',round(m['nativeSelectedVertices']['rmsMM'],3),'coef MAE',round(m['coefficientMAE'],3),'held local IoU',round(m['heldLocalFeatureIoU'],3),'strict new selected',m['physical']['selected']['newVsExactAuthor'])"),
n.v4.new_markdown_cell('## Real same-camera source, seed, fitted A/B\nSource original atlas mapped on actual geometry; simplified unlit source-safe visual. First two columns train; other five genuinely held cameras, same native identity.'),
n.v4.new_code_cell("display(Image(filename=str(P/'results/actual-held-expression-board.jpg')))"),
n.v4.new_markdown_cell('## Actual clay and visible wire\nF01 expression is close in B. F02 cannot be called a closed-eye smile, despite a very good exterior silhouette.'),
n.v4.new_code_cell("display(Image(filename=str(P/'results/actual-geometry-board.jpg')))"),
n.v4.new_code_cell("print('Aggregate')\nfor k, v in r['aggregate'].items():\n print(k,{x:round(y,4) for x,y in v.items()})\nprint('Locked gates:')\nfor k,v in r['gates'].items(): print(k,'PASS' if v else 'FAIL')"),
n.v4.new_markdown_cell('## Reusable inference and limitation\nLocal pixel measurements make native controls much more observable, but an unrestricted additive dictionary can substitute pupil changes for actual lid closure. Next separately frozen hypothesis: infer physical eyelid opening/closed family and mutually exclusive controls from observed local shape before continuous fitting. This experiment does not establish that method. Original replay scripts acquire.py → fit.py → evaluate.py require authorized exact original files and the pinned source reader. The notebook performs only frozen result verification.')
]
nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'},'execution':'In-process IPython cell execution; local sandbox prohibits TCP socket-based Jupyter kernel. No experiment rerun.'})
os.chdir(H);shell=InteractiveShell.instance();count=0
for cell in nb.cells:
 if cell.cell_type!='code':continue
 count+=1
 with capture_output(display=True) as cap:
  res=shell.run_cell(cell.source,store_history=False)
 if not res.success:raise RuntimeError(str(res.error_before_exec or res.error_in_exec))
 outputs=[]
 if cap.stdout:outputs.append(n.v4.new_output('stream',name='stdout',text=cap.stdout))
 if cap.stderr:outputs.append(n.v4.new_output('stream',name='stderr',text=cap.stderr))
 for it in cap.outputs:outputs.append(n.v4.new_output('display_data',data=it.data,metadata=it.metadata))
 cell.outputs=outputs;cell.execution_count=count
n.validate(nb);n.write(nb,H/'experiment.ipynb');print('actual executed cells',count,'outputs',sum(len(c.get('outputs',[]))for c in nb.cells))
