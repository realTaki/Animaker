"""Execute source-safe reader cells on the actual frozen JSON/images (no candidate fit, render, or geometry)."""
from pathlib import Path
import json,base64,io,contextlib,hashlib
D=Path(__file__).resolve().parent
nb={'cells':[],'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}},'nbformat':4,'nbformat_minor':5}
def md(text):nb['cells'].append({'cell_type':'markdown','id':f'm{len(nb["cells"]):03}','metadata':{},'source':text.splitlines(keepends=True)})
scope={'D':D,'json':json,'Path':Path,'hashlib':hashlib}
def cell(text):
 outputs=[]
 def show(name):
  p=D/name;b=p.read_bytes();mime='image/jpeg'if p.suffix=='.jpg'else'image/png'
  outputs.append({'output_type':'display_data','data':{mime:base64.b64encode(b).decode('ascii'),'text/plain':[name+' sha256 '+hashlib.sha256(b).hexdigest()]},'metadata':{}})
 scope['show']=show
 b=io.StringIO()
 with contextlib.redirect_stdout(b):exec(compile(text,'reader-cell','exec'),scope)
 if b.getvalue():outputs.insert(0,{'output_type':'stream','name':'stdout','text':b.getvalue().splitlines(keepends=True)})
 n=1+sum(c['cell_type']=='code'for c in nb['cells']);nb['cells'].append({'cell_type':'code','id':f'c{n:03}','execution_count':n,'metadata':{},'outputs':outputs,'source':text.splitlines(keepends=True)})
md('# Q3/e60 — Open-root short accent from actual native source / 真实原生小发束开根\n**One qualified original Akane CC0 lock, both strict7/8 reject; B comparative4/7. Separate real cap-only contact mechanism.**\nSource-assisted known original ordered root and actual two-view silhouette acquisition; no selected true interior P to fitter. Original source not redistributed. [Full protocol and scope](README.md).')
cell("""q=json.loads((D/'source-qualification.json').read_text())
print('Actual author source',q['sourceSHA'])
for k,v in q['sourceCohort'].items():
 print(k,'eligible:',v['eligible'],'root max/median mm:',round(v['rootDistances14MaxMM'],3),round(v['rootDistances14MedianMM'],3),'actual isolated masks:',[z['pixels'] for z in v['observations']],'single-interval rows:',v['actualCommonSingleIntervalRows'],'/',v['actualCommonRows'],'assembled:',[z['ownerPixels'] for z in v['assembledActualVisibleRoster']])
print('Native animation stacks:',q['sourceAnimationInventory']['sourceAnimStacks'])
show('observations/1975-train-0-clay.png')
show('observations/1975-train-90-clay.png')
show('observations/2011-qualified-90-assembled.png')
""")
md('## Matched curve, cross-section and root contract\nA and B: same 71 physical vertices / 133 exterior faces, same known native ordered seven-point open root at initialization, same actual masks, equal query ceilings. A retains six extra root freedoms; B anchors those six. Independent width/depth/taper/roll over the transported cubic centerline. No whole groom or independent role claim.')
cell("""f=json.loads((D/'candidate/fit.json').read_text())
s=json.loads((D/'candidate/freeze.json').read_text())
print('Immutable candidate freeze SHA:',hashlib.sha256((D/'candidate/freeze.json').read_bytes()).hexdigest())
for a,z in f['status'].items():
 print(a,'controls',len(z['shapeControls']),'actual requests',z['actualForwardCalls'],'TRF nfev',z['reportedNFEV'],'status',z['optimizerStatus'],'RMSE mm',round(z['trainRMSE_mm'],4))
print('True source selected interior opened by fitter:',s['originalTargetDecodedInFit'])
""")
md('## Actual fixed held views, true native shape and source-relative physical contact\nActual source has inherited contacts. Both preserve a clean isolated open-root topology; this is insufficient for host assembly. Each candidate and original seen from the same known held camera gauge.')
cell("""r=json.loads((D/'evaluated/result.json').read_text());a=r['trueActualSourceAndArms']
assert hashlib.sha256((D/'evaluated/result.json').read_bytes()).hexdigest()=='8207186e2b1bef757542ac974243a8c03116963b1c6c9ef06a13cc89a8d4e9bd'
print('Native source strict host/off-root',a['source']['contact']['pairs'],a['source']['contact']['offRootPairs'])
for k in ['A','B']:
 v=a[k];c=v['contact'];h=v['held']
 print(k,'absolute',v['strictGatesPassed'],'/8','tip mm',round(v['actualTipErrorMM'],3),'section mm',round(v['meanSectionErrorMM'],3),'surface p95 mm',round(v['surfaceError']['symmetricP95MM'],3),'isolated/assembled IoU',round(h['meanIsolatedIoU'],4),round(h['meanAssembledOwnerIoU'],4),'new total/off-root native IDs',c['newHostCount'],c['newOffRootHostCount'],'actual root max mm',round(c['rootMax14MM'],3))
 print('  failed',[n for n,p in v['gates'].items()if not p])
print('B relative',r['relativeGatesPassed'],'/7',r['relativeFixedRootGates'])
show('evaluated/actual-held-isolated.jpg')
show('evaluated/actual-held-assembled.jpg')
""")
md('## Cap-only actual geometry diagnostic\nNo additional fit. Same B physical vertices and all 133 exterior faces. Add only five root cap triangles; no causal confusion with A/B root variation. The original root lies inside retained host context, so invisible added faces can add contacts.')
cell("""v=a['Bcap']['pureCapComparison']
print('same physical P / exterior I',v['sameBPhysicalP'],v['sameExteriorI'])
print('added triangles',v['additionalTriangles'],'cap-only strict host pairs',len(v['capFaceOnlyStrictHostPairs']),'additional native host IDs',v['additionalHostIDsVsB'])
print('actual cap pixels across all seven assembled held views',v['actualCapVisiblePixelsAllViews'])
print('visible owner-mask deltas',v['actualCapOwnerDeltaAllViews'])
show('evaluated/actual-root-wire.jpg')
""")
md('## Execution provenance / limits\nThe first evaluator failed before selected target decode due to shared module-path shadowing. Approved one-line import-only recovery used the exact existing frozen A/B, original prereg hash and actual evaluator mathematics unchanged. Ordinary static meshes only; native Head weights known, no qualified original animation. Do not promote either fitted lock as physically accepted or generalize to other hair.')
cell("""p=json.loads((D/'provenance-and-resources.json').read_text())
print('source qualification seconds',round(p['actualSourceAcquisitionSeconds'],3))
print('first execution and approved recovery, combined seconds',round(p['recovery']['combinedExecutionS'],3),'peak process tree KiB',p['recovery']['combinedPeakKiB'])
print('original evaluator',p['recovery']['evaluatorOriginalSHA'])
print('one-line import-only evaluator',p['recovery']['evaluatorImportOnlySHA'])
print((D/'evaluator-import-only.diff').read_text())
""")
# Reader default D survives ordinary execution in notebook root; image display uses actual saved bytes.
for c in nb['cells']:
 if c['cell_type']=='code':
  c['source']=['from pathlib import Path\n','import json,hashlib\n','from IPython.display import display, Image\n','D=Path(".")\n','show=lambda p: display(Image(filename=str(D/p)))\n']+c['source']
  break
(D/'experiment.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
