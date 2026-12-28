"""Build one executed reader notebook from measured outputs (not a solver rerun)."""
import argparse,base64,json,os,statistics
from pathlib import Path
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
P=Path(__file__).resolve().parent
nb=nbf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}})
md=lambda s:nb.cells.append(nbf.v4.new_markdown_cell(s))
code=lambda s:nb.cells.append(nbf.v4.new_code_cell(s))
md("""# Q9/e4 — Native CPU camera verification and export audit

**Result: adopt an optional fast local geometry/diagnostic route, not a replacement for production color or strict topology validation.** Official Google Three-Live v2.0.1 on Linux aarch64 (Apple/macOS not used), native standalone 15,528,648-byte release. [Release](https://github.com/google/three-live/releases/tag/v2.0.1) · [Pinned source ca01ccb7…](https://github.com/google/three-live/tree/ca01ccb70c4928ca0947e303138f466b6c992e59) · Apache-2.0. The downloaded byte hash is in config.json.

One actual original Willow head (15 meshes / 2,526 render vertices / 4,000 triangles) and its existing six reference views, plus two fixed pitched diagnostic cameras. All inputs are exact hash-pinned; the geometry is unchanged and remains a work in progress. The actual full rig is used separately to audit data and loader preservation.

- **Primary:** fixed perspective CPU vs ordinary stock GLTFLoader r179.1; cold native loop. All registered masks pass; ordinary color and nominal clay fail.
- **Follow-up:** use the official persistent MCP Node engine for the same eight frozen mask requests. Identical PNGs, much lower overhead. A deterministic view-only tone-map compensation on skin/iris textures substantially improves four actual appearances, but does not establish generic shader parity.
- **Validation:** native clearance is valuable alongside canonical strict intersections. It has a different meaning and the full rig exceeds native validator caps. Direct conversion can preserve the existing binary geometry even when validation rejects.

This notebook displays the actual measured, stored run; default reading does **not** replay either renderer. The code/config below reproduce the real inputs when supplied locally. No synthetic character or private game assets are included.""")
code("""from pathlib import Path
import json, statistics, hashlib
from IPython.display import display, Image
P = Path.cwd()
cfg = json.loads((P/'config.json').read_text())
r = json.loads((P/'result.json').read_text())
f = json.loads((P/'followup.json').read_text())
d = json.loads((P/'export-diagnosis.json').read_text())
print('Release and CPU binary:', cfg['official'])
print('Original frozen primary:', json.loads((P/'result-provenance.json').read_text())['originalPrimarySha256'])
print('Recorded primary gates:', r['gates'])""")
md("""## 1. The key interoperability problem: head framing and known perspective

Direct GLB support really works: an initial 640×640 native quad rendered in approximately 0.09 s, but the isolated head was tiny because the elevation auto-frame includes ground y=0; direct GLB import uses no authored camera in the rendering path. In the release [renderer](https://github.com/google/three-live/blob/ca01ccb70c4928ca0947e303138f466b6c992e59/compiler/src/render.rs), camera mode is perspective and FOV is at least 5 degrees; front/right are special orthographic auto-fit. We use the documented [asset resolver](https://github.com/google/three-live/blob/ca01ccb70c4928ca0947e303138f466b6c992e59/compiler/src/asset_resolver.rs) empty group, fit:none, anchor:origin, and exact original GLB. Source positions are not translated, scaled, or regenerated. In stock and native the same target, eye, lights and perspective matrix are used. The target distance 4 m and FOV approximately 5.925 degrees approximate the earlier source orthographic framing. The source camera is not measured ground truth. Native validator confirms all eight asset resolutions; proxy-export world transform and geometry/attribute readback are exact.

Source mask comparison excludes y≥320 (original design includes shoulders, this head ends at the neck); no per-frame realignment or normalization. Native red-mask classification is deterministic; stock red ID readback is from exact actual GLTFLoader. Native two-sample antialias coverage and stock pixel filtering can differ near the edge.""")
code("""print('yaw/pitch | fixed-mask IoU | boundary P95 | source IoU stock/native | RGB MAE native | clay MAE native')
for x in r['rows']:
    q=x['camera']; ss=x.get('sourceStockIoU'); sn=x.get('sourceNativeIoU')
    pair='—' if ss is None else f'{ss:.5f} / {sn:.5f}'
    print(f"{q['yaw']:+7.2f}/{q['pitch']:+3.0f} | {x['fixedIoU']:.6f} | {x['contour']['p95']:.0f}px | {pair:20s} | {x['color']['MAE255']:5.2f} | {x['clay']['MAE255']:5.2f}")
print('Average fixed-mask IoU:', round(statistics.mean(x['fixedIoU'] for x in r['rows']),6))
print('Max source IoU difference:', max(abs(x['sourceStockIoU']-x['sourceNativeIoU']) for x in r['rows'] if 'sourceStockIoU' in x))
print('Static bound report max absolute rounding error (m):',r['sourceStaticBounds']['maxAbsM'])
display(Image(filename=str(P/'analysis-primary.jpg')))""")
md("""The nominal clay materials are matched, but Three-Live also honors imported vertex colors (ear color remains visible) where the stock uniform material override ignores them; this is an additional material/lighting-semantic mismatch, not altered physical geometry. CPU appearance differs greatly under the fixed-color source material and compared clay. Neither appearance gate passes. Native built-in reference tool returned 0.866 **normalized** silhouette IoU and flagged foreground segmentation unreliable; this metric auto-centers/scales and includes source shoulder crop. It is not the registered six mask IoU reported above.

## 2. Native bounds, linter and actual clearance

The native [spatial linter](https://github.com/google/three-live/blob/ca01ccb70c4928ca0947e303138f466b6c992e59/compiler/src/spatial_lint.rs) TL306 checks near-coincident opaque sibling AABB overlap, not internal triangle crossing. TL308 tests same-facing nearly coplanar largely axis-aligned faces with minimum overlap area 0.05 m² and plane tolerance 5 mm. These thresholds target architecture-scale issues, not anime lids and lash seams. The [measure implementation](https://github.com/google/three-live/blob/ca01ccb70c4928ca0947e303138f466b6c992e59/compiler/src/spatial_measure.rs) queries BVH triangle surface clearance including touch. On the actual joined lid/sclera a valid shared edge is a zero-distance intersection. On the independently known bad Q9/e1 cheek, true strict crossings also yield zero distance. A scalar zero cannot distinguish them. The actual Q9/e1 cheek's 31 outside-root pairs correspond to **200 raw strict pairs** including 169 within the root. Native validate does not report the 80 actual same-primitive long-lock self crossings. Continue using the actual canonical strict gate together with intended attachment semantics and pose-specific tests.""")
code("""for k in ['joined-eye','opposite-iris','bad-cheek']:
    x=r['measure'][k]; y=x['measure']['surfaceClearance']
    print(k, 'canonical strict pairs',x['actualStrictPairs'],'native clearance mm',round(1000*y['distance'],4),'intersecting',y['intersecting'],'touching',y['touching'],'exact',y['exact'])
print('Actual same-primitive long-lock strict pairs:',r['measure']['badLongSelfPairs'])
for k,v in r['validation'].items():
    print(k, v.get('valid'), v.get('counts'))
print('Native normalized comparison (distinct from our fixed scale):',r['nativeReferenceMetric'])""")
md("""## 3. Export and actual independent stock loading

The release direct conversion path rewrites/optimizes embedded GLB textures rather than demonstrating an independent successful native skeletal load. Both skin/iris PNG pixel arrays are exact. Original head and full actual wardrobe rig were loaded again by ordinary stock GLTFLoader, and all decoded geometry, indices, normals, UV, joint/weight, inverse binding, morph and animation track data were preserved. Rig has 215 skins, with some 198-joint skins; native validator's actual 32-skin/128-joint caps reject both strict and web settings. Hence do not use the native validator as rig acceptance. Direct GLB convert nonetheless returns an ordinary GLB. Raw material/node metadata changes are tiny floating-point roundoff, not byte-identity; original file remains canonical. Native proxy asset assembly also has exact geometry/attributes and original world transforms, creates lights, and does not export the camera. Stock-rendered direct converted head is pixel-exact in six views; two have negligible numeric mean difference. No animated pose or performance assertion.""")
code("""for k in ['head','rig']:
    x=r['exports'][k]; print(k, x['exactDecodedAccessorCount'], '/',x['accessorsInput'],'all decoded accessors exact; stock meshes',x['stockLoadback']['meshCount'],'clips',x['stockLoadback']['clipCount'])
    print('  geometry/skin/morph runtime exact:',d[k]['browserGeometrySkinAndMorphExact'],'stock animation tracks exact:',x['stockLoadback']['exactLoadedAnimations'])
    print('  material/node maximum numeric delta:',d[k]['materials']['maxNumericAbsDelta'],d[k]['nodes']['maxNumericAbsDelta'],'world matrices',d[k]['worldMatrixMaxAbs'])
print('Proxy geometry/world/UV/normal/index exact:',d['proxy']['allWorldGeomAttributesExact'])
print('Stock render direct-convert per-view MAE:',[x['stockDirectExportImageMAE255'] for x in r['rows']])""")
md("""## 4. Bounded diagnostic: persistent CPU MCP instead of repeated cold compilation

All 8 same frozen mask scripts use one real local MCP process and the official Node engine. The process loads its own sandbox worker and accepts local approved asset references. No external network, browser or model provider. We compare output files including all PNG bytes against cold Boa. Initial cold direct quad 0.09s was unmatched; do not use it for camera-matched performance. Cold native 24 distinct renders (8 color, 8 clay, 8 mask) are measured independently by mode. The stock head session includes load/readback, four rows of eight renders (original, clay, mask, converted), screenshot, repeat and shutdown. It is a useful aggregate wall measurement but not an equal-draw-count comparison with native. The warm/cold **eight mask** ratio below is exact matched workload. This is practical for deterministic agent-facing geometry/outline loops; color/style and rig still use ordinary stock loader. Local native QA can proceed without a browser.

**Reusable tested command:** start the pinned binary using its documented --engine node --asset-dir path/to/approved-assets mcp stdio mode. Send initialize (2024-11-05), notifications/initialized, then tools/call three_live_render with exact script inputPath, view camera, width 280, height 350, grid false, annotations false, outputPath. Read result/PNG, verify actual input SHA and expected viewport, close stdin and wait/terminate this one owned process. The actual working helper is followup.py:mcp, no extra web server or installed runtime. Keep independent strict/camera registrations.""")
code("""cold=r['runtime']['nativeColorClayMaskSeconds']['mask']; warm=f['engine']['totalSeconds']
print('Same 8 masks, 280×350: cold Boa seconds',round(cold,3),'persistent local MCP Node seconds',round(warm,3),'speedup',round(cold/warm,2))
print('Exact repeated PNGs:',all(x['pngExactVsColdBoa'] for x in f['engine']['rows']))
print('Individual warm MCP seconds:',[round(x['seconds'],4) for x in f['engine']['rows']])
print('Cold native modes total:',r['runtime']['nativeColorClayMaskSeconds'],'stock aggregate session:',r['runtime']['stock']['head']['coldBrowserSeconds'])
print('Independent native cold repeated image exact:',r['repeatNative'],'stock repeated screenshot exact:',r['stockRepeatPixelsExact'])""")
md("""## 5. Actual post-primary appearance mechanism test

CPU release importer does not lower the exact unlit material extension for the CPU draw, and native shader applies PBR lighting plus ACES-style rational transfer and gamma 2.2. A diagnostic copy of two actual textured fixed surfaces (skin and iris only) keeps the original binary prefix and all positions, normals, UVs, indices, hierarchy and all other materials. It maps existing texture colors deterministically through the inverse published CPU tone map: solve the positive root of (2.51−2.43y)x²+(0.03−0.59y)x−0.14y=0, y=(sRGB/255)^2.2. Store x/8 as gamma encoding and set emissive strength 8, black metallic base. No optimization against source/held, no geometry or original file changes; other materials including the vertex-colored ears are not repaired. Four specified cameras (0,3,6,7) tested front/back and additional pitch; plateaus are pixels within two RGB units of frozen stock skin palette, not all facial features. This confirms an interesting debug-view workaround, not a generic GLB material conversion or new main acceptance gate.""")
code("""for x in f['emissiveRows']:
    a,b=x['oldNative'],x['emissiveNative']
    print(f"camera {x['index']:02d}: whole {a['wholeInteriorMae']:.3f} → {b['wholeInteriorMae']:.3f}/255; flat plateau {a['flatPlateauMae']:.3f} → {b['flatPlateauMae']:.3f}/255 (P95 {b['flatPlateauP95']:.0f})")
display(Image(filename=str(P/'analysis-emissive.jpg')))""")
md("""## 6. Reproduce the same actual study locally

All original source files must match config.json. The initial quick direct render was an exploratory capability check; the scored protocol/config/native driver froze before primary native acquisition, stock driver and evaluator locked before paired scoring, and the explicit follow-up protocol froze after the immutable primary result. The persisted sanitized receipt differs only by three local input pathname strings. Use the same released binary and exact historical inputs, not generated substitutes. The code cells below **document an optional live run**; the default execution displays the stored verified record above.

1. Download the official pinned native ARM64 asset from [the release](https://github.com/google/three-live/releases/download/v2.0.1/three-live-cli-linux-aarch64), verify sha256 and executable permission. No install script needed. Set external source paths and matching QA runtime, original Three dependency. Python shared QA environment uses numpy, scipy and Pillow. Stock comparator requires local permitted headless Chromium, Node22, and the pinned r179.1/esbuild dependency. Native only does not.
2. Enable the optional cell using ANIMAKE_Q9E4_REPLAY=1 and the environment paths indicated. Fresh output directory required. It runs exact original native/stock/evaluation programs, then the single bounded mechanism follow-up. This is real replay (source role assets supplied externally), not regeneration of input characters. Timing may vary by runtime; no performance recommendation based on extrapolation.
3. For practical daily use run local native mask capture through the above tested persistent MCP helper; use existing strict gate and stock color/rig as final inspection.""")
code("""import os, subprocess, sys
if os.getenv('ANIMAKE_Q9E4_REPLAY') == '1':
    e=os.environ
    out=Path(e['Q9E4_OUT']).resolve()
    py=sys.executable
    src=['--source',e['Q9E4_SOURCE']]
    inp=['--head',e['Q9E4_HEAD'],'--rig',e['Q9E4_RIG']]
    bad=['--bad',e['Q9E4_BAD']]
    cli=['--cli',e['Q9E4_CLI']]
    od=['--out',str(out)]
    subprocess.run([py,'run_native.py',*src,*inp,*bad,*cli,*od],check=True)
    subprocess.run([py,'run_stock.py',*inp,*od,'--node-modules',e['Q9E4_NODE_MODULES'],'--chromium',e['Q9E4_CHROMIUM'],'--chrome-root',e['Q9E4_CHROME_ROOT']],check=True)
    subprocess.run([py,'evaluate.py',*src,*inp,*bad,*od,'--qa',e['Q9E4_QA']],check=True)
    subprocess.run([py,'diagnose_export.py',*inp,*od],check=True)
    subprocess.run([py,'followup.py',*cli,*od],check=True)
    subprocess.run([py,'make_board.py',*src,*od],check=True)
else:
    print('Stored actual results displayed. Optional replay disabled (requires exact external role inputs).')""")
# In-process IPython actual execution and captured display outputs, no network kernel.
shell=InteractiveShell.instance();os.chdir(P);i=0
for cell in nb.cells:
 if cell.cell_type!='code':continue
 i+=1;cell.execution_count=i
 with capture_output() as captured:
  result=shell.run_cell(cell.source,store_history=False)
 if not result.success:raise RuntimeError(str(result.error_in_exec or result.error_before_exec))
 outputs=[]
 if captured.stdout:outputs.append(nbf.v4.new_output('stream',name='stdout',text=captured.stdout))
 if captured.stderr:outputs.append(nbf.v4.new_output('stream',name='stderr',text=captured.stderr))
 for x in captured.outputs:outputs.append(nbf.v4.new_output('display_data',data=x.data,metadata=x.metadata))
 cell.outputs=outputs
nbf.write(nb,P/'experiment.ipynb')
print('Executed',i,'cells, inline images',sum('image/jpeg'in o.get('data',{})for c in nb.cells for o in c.get('outputs',[])))
