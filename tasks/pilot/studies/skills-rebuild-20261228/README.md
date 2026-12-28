# Pilot — independent end-to-end rebuild (WIP; visual/physical reject)

An original role exercise from canonical `tasks/pilot/inputs` and P/I/UV authoring utilities in Animake, not a modification of the prior full character. The design and AI generated views are the references; their pose, yaw and hidden geometry are not ground truth. Existing full GLB `debe36af…` is only a rendered comparator. Exact new GLB `c1e4d944c5a9e8969121a896afcc5c62928c7e484e9e11369da47f595428643f` remains in the author working directory. It is a real reloadable rigged WIP, not the production asset.

- Native 18,074 V / 34,752 T, 151 primitives, 24 separate tapered closed hair locks (6,624 T), one connected skin carrier with two apertures, closed white optical parts and separate iris/pupil/glint/lash/brow surfaces, 132 intended-closed pieces all boundary-free, actual joints and weights (29 joints).
- Prior complete export: 311,272 T, 34 meshes and 29 animations. Rebuild reduces triangle count 88.84%; this does **not** prove higher art quality. Front approximate silhouette IoU .7589→.7576, profile .8700→.7279, back .7854→.8965. New side hair/face, neck/ear and coat remain visibly inferior in several source-defined details.
- Exact static QA: all primitive nonmanifold, degenerate, orientation-bad counts 0; selected 59 individual meshes strict-self zero. Head skin 64 boundary edges (two actual eye openings); separate pigments/optics intentionally open. Raw cross-primitive counts: hair/ear34, hair/hair2516, hair/garment584, glove/garment410; no hair/bare-skull or oral/skin crossings in this selected rest comparison. Deliberate root and overlap regions not classified as physically valid just because hidden.
- Native GLTFLoader reimport 151 skinned meshes, rest error <0.1µm, native Idle_Look/Walk_Loop clips sampled. Four posed states independently evaluated with base strict predicates; selected intra-mesh self zero, inter-layer contacts remain (see receipt). No qualified facial blink or closed oral motion, garment simulation, or full-motion collision claim. UV attributes are present; fixed vertex pigmentation and generic rough materials, not a fully qualified UV atlas or baked textures.
- Time: start 20:12:26Z; first full actual GLB 20:24:00.999Z; first verified stock screenshot 20:24:53.408Z; final GLB 20:29:52.179Z; first detailed final bare/pose view 20:32:50.722Z. Actual build timings and each real QA stage in `timeline.json`; inclusive wall times, no invented exclusive labor or queue estimates.

## Reproduce
Use the exact canonical Git snapshot `a0aff4f53d1b05ee58c7e3fa4db0fa3222424fd5` (or ensure the existing generic helpers are byte identical); paths of source references under `tasks/pilot/inputs`. Set `REPO` to its local root. Python environment with NumPy/SciPy/PIL/OpenCV, existing Node and repo Three.js/esbuild. No model inference or training. From a fresh writable copy of these source files:

```sh
python hair_guides.py
node make_hair.mjs "$REPO"
OPENBLAS_NUM_THREADS=1 python build.py "$REPO"
python raw_qa.py "$REPO" candidate.glb final2-qa.json
node pose_readback.mjs "$REPO" candidate.glb final-posed-readback.json
python pose_qa.py "$REPO" candidate.glb final-posed-readback.json posed-qa.json
```

Source `viewer.mjs` and `viewer-details.mjs` are the actual stock renderer inputs. Bundle with existing esbuild (browser platform, nodePaths repo node_modules). `capture.sh` is original author command on PHX: set the working path and capture helper path for the local replay, supply an isolated headless Chromium profile (the script deletes only its own ephemeral page/profile). Existing direct CDP helper is included. Verify exact embedded GLB hash and READY before accepting a screenshot. Comparative `compare.py` uses actual native snapshots `previous.png`, `final2.png` with fixed source nominal views; no horizontal scale fitting or per-view camera optimization.

## Workflow lessons

The actual semantic aperture cutter avoided a pasted eyeball and provided a native 64-edge open boundary and an oral pocket. Generic crescent sweep returned 24 independent editable locks and consistent primitive winding, but layout/overlap/ear clearance remain unsolved. An initial marching-cell hand was over-tessellated; reducing only its grid produced a real reduction (final hand 8,256 T) while preserving separate fingers, still a large semantic budget. Curve inspection and source comparison revealed the late side-scalp gap, motivating re-routing the two side-crown locks; this improved skin coverage at the cost of 34 physical ear contacts and remains a visible style failure. Stock own-source visual render and same-state contact counts identify real residuals that silhouette and triangle count alone miss. Current GLB offers native controller motion but needs art and contact repair before product use.

See `experiment.ipynb` for the actual build-time receipt, actual native-render comparison, native geometry data, four sampled pose gates and reference-contour diagnostics. All listed raw outputs are genuine local reimport/captures, not generated 2D previews.


## Canonical WIP archive

Canonical study includes exactly one final `candidate.glb`, the original actual comparison and detail images, original executed reader and independent QA. The prior/full raw stock atlases remain external by exact digest; regenerate them with the original renderer and the same prior GLB SHA. `capture.sh` now uses an explicit `BROWSER_WORK_DIR` and the local exact CDP helper; input hash paths are relative to repository root (verify from that root). [Independent actual peer review](independent-qa.json), [original handoff and archive lineage](archive-lineage.json), [single current workflow reader](experiment.ipynb). The real candidate remains a research/practice WIP and does not replace any production role.


## One budget-reduction follow-up (rejected)

Head, hair, hands and garment density dropped. The 25k soft goal was missed by 646 triangles; actual +90° silhouette IoU .961734 < .97, one genuinely new lock pair at rest and all four held native states, visible skin leak through the black collar (torso/top 197→289 strict pairs). Retained native vertex rows/joints/UV/clip samples exact. Actual optimizer 4.823 s, inclusive launch-to-board 2m08s. The torso/top diagnostic followed the actual visible leak, rather than being a preregistered contact family.

See the appended [single current practice reader](experiment.ipynb), [independent peer receipt](budget-reduction/independent-qa.json) and [actual same-camera comparison](budget-reduction/budget-comparison.jpg). Prior source and original WIP GLB unchanged. The rejected candidate and full raw captures remain external by exact hashes in [archive lineage](budget-reduction/archive-lineage.json).
For replay, set PILOT_BASELINE to the verified original work directory (original archived GLB plus regenerated captures) and ANIMAKE_REPO to the canonical root; path-only evaluator adapters accept these explicit values.
