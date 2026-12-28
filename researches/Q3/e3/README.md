# Q3/e3 — Actual Manju R85 hair stage and cross-layer clearance diagnostic

[Read the current executed experiment notebook](experiment.ipynb) for the complete visual analysis, measured results and replay entry.

**Result: reject the single-strand smoothing candidate.** This actual experiment diagnoses why a smoothly swept raw ribbon becomes visibly wrinkled in later physical shape repair, then tests one bounded continuous centerline ablation against the real neighboring solids and actual reference images. No new role shape was promoted.

![Actual source, ordinary R85 GLB and rejected smoothing candidate, with measured cross-section turn](actual-r85-curvature.jpg)

The top row is the actual supplied reference images, middle row is ordinary fixed-geometry R85 GLB, and lower row is the rejected fixed smoothing candidate. Green/ochre/blue/red plotted ring turns are actual raw sweep, posterior clamp, final R85 and rejected candidate. This screenshot/comparison is authorized visual analysis, not a share of source mesh/texture/coordinates. Decorations hidden in both actual renders. The source frame fit/held labels are as observed, not a true shared 3D strand correspondence.

## Actual stage diagnosis

R85 ordinary GLB SHA-256 `2121a8fd1813666699f9509f17d73209c525271c51ff18cab6d98ec6bb475742`; all 73 physical hair position/index arrays exactly matched the audit; 60,544 actual physical triangles. Stage probes rerun the historical role with the exact option selection and assert that instrumentation changes **no P/I**. Four representative centerline maximum turns (degrees, specified interior rings):

| Actual physical lock | Raw shared sweep | Posterior clamp | Final R85 |
|---|---:|---:|---:|
| Rear mantle 0 | 10.89 | 22.30 | 27.28 |
| Rear mantle 7 | 3.77 | 27.68 | 27.68 |
| Rear mantle 8 | 3.65 | 38.76 | 36.17 |
| Inner rose curtain 10 | 1.04 | 31.31 | 29.90 |

The retained raw shared sweep itself is much smoother than some subsequent independently clamped sections. This is an actual production-geometry diagnosis, not a claim that all wrinkles are caused by one operation.

Bounded continuous displacement of the existing 37-section lock0 used an eight-control B-spline on the actual fixed topology, the actual source's **weak visible dark occupancy cue** and fit-only observations. All other physical solids remained unchanged. The selected full amplitude changed 168 vertices; +1,041 actual strict new triangle pairs (158 new head/cloth-domain pairs), 650 removed, 1,537 → 1,928 selected-lock pairs. Every tested backtracking amplitude failed the no-new-pair requirement (1 / .5 / .25 / .125 gave 1,041 / 706 / 410 / 223 new pairs). The held visible source cue was unchanged, no new visual acceptance. Individual smoothness improvement cannot license inter-layer penetration. Keep coupled continuous clearance as the next hypothesis, not a production promotion.

Exact actual aggregate scalar measurements, gate states and original output digests: [receipts/actual-aggregate.json](receipts/actual-aggregate.json). Raw source geometry, fitted centers/controls, actual source frames, ID masks, full GLB, audit arrays and generated HTML bundle are **not** included. Only the one actual diagnostic screenshot above is shared.

## Actual implementation and replay

- `code/stage-probes.patch`: exact historical instrumentation hunks to the existing role module, not a duplicate of actual role code. The runner patches a temporary copy and relocates imports, never the production source.
- `code/hair-r85-stage-runner.mjs`: exact historical actual stage call and all 73 geometry assertions, external path relocation only.
- `code/base-sections.mjs`: recovered producer for the originally inline raw base receipt: actual role guide → observed67 edit → existing `sweptRibbonData`. The original inline source was not separately saved; this adapter regenerates all 72 historical actual rows **byte-for-byte** using the existing actual code. No role-guide data embedded.
- `code/hair-r85-sweep-diagnostic.py`: original actual GLB physical-ring/raw-section curvature metrics.
- `code/hair-lock0-contact-baseline.py`, `hair-lock0-continuous-ablation.py`: original exact contact/bounded ablation code, private paths relocated. The standalone baseline originally computed actual 1,537 pairs then failed to serialize NumPy integer Counter keys; cast keys to native ints only, no contact/geometry logic change. The final historical baseline receipt was produced by the ablation.
- `code/hair-lock0-ablation-render.py` and `hair-lock0-ablation-viewer.mjs`: original true ordinary GLB geometry readback and actual screenshot capture; generated bundle builds privately from the role's existing installed Three.js/esbuild, no bundled dependency duplication.
- `run.py`: one current actual replay entry using an external role source, external private data layout, canonical exact geometry QA, and a new outside-repository working directory.
- [Code lineage](receipts/code-lineage.json), [private input identity manifest](receipts/private-input-identities.json), [actual clean replay verification](receipts/clean-replay-verification.json).

### Stored aggregate without private data

```sh
python run.py --stored-results
```

### Replay actual historical inputs

Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Pillow 13, Playwright 1.62; Node 24.24.0 and historical role dependency versions (Three.js 0.179.1, esbuild 0.28.2) installed in the external authorized role checkout. The historical role layout was reference/manju from original commit 93fa05b2340cf823bf69ca91dd304821aadca59b; its reachable successor [166661b](https://github.com/realTaki/Animaker/tree/166661b445d227bb5f4a21f2b21d464235b3d103) has the exact same Git tree 69f006ee59d83c34c8c0481a64dda485b19114f3 and original layered-hair.mjs SHA-256 3505604ecaf63e28fbd6a85759cf85bf0ac752ef31bc86bbcabf1d224e3b7a46. Use that historical source in a temporary external checkout. Current consolidated scratch/manju has different module bytes and is not this exact historical replay. Use `--role-dir` explicitly if the role folder is relocated. The runner refuses to label a differing role source an exact historical replay.

For an authorized compatible role checkout, its own current R85 commands generate the ordinary asset and audit into new private locations:

```sh
# in the compatible role root, using its existing current selector
node tools/manju/current.mjs export /private/r85/rear85-final-portable
node tools/manju/current.mjs audit  /private/r85/rear85-final-audit
```

The historical real source reference frames, calibrated camera metadata and actual model ID frames must be supplied externally, in the exact original relative layout and SHA values listed in `private-input-identities.json`. They are not reconstructable from the aggregate. The runner uses private links to original validated input bytes, not copied media or a source backup.

```sh
python run.py --role-root /private/compatible-Animaker \
  --private-input-dir /private/r85 \
  --workdir /tmp/new-r85-diagnostic-private \
  --chromium /path/to/existing/chromium
```

For actual physical stage/raw sweep diagnosis only (no source frame/Chromium input requirement), add `--scope diagnosis`; its inputs are the exact ordinary GLB, actual audit and compatible role source. For the full actual replay use `--scope all` (default). All outputs/arrays/HTML/screenshots are generated privately outside the repository.

**Actual clean replay verified:** all seven historical actual output files byte-identical (raw receipt, stage trace, physical sweep metrics, contact baseline, continuous ablation, standard-loader geometry receipt and rendered JPEG), including exact 73 physical P/I assertions. Stored digest results do not substitute for a replay when external inputs are unavailable.

The role-free [continuous coupled clearance contract](../../../base/neutral-study/continuous-cross-layer-clearance.md) records the next geometry hypothesis. No synthetic experiment result is used here.

Original source handoff SHA-256 1c37181a6062bc0d4e46e5c9301bc1001004e7ded55b47e3533d415c7cc49e69 and manifest 7b4db290e397d8dd26a92daa616d389b07092c6a3fd3d0d9f10011ee9b77dfe1. The source executables, instrumentation patch, input/result receipts and single actual screenshot are unchanged.

## Same physical geometry: Barbara authored normal field

The current executed notebook also presents a controlled real Barbara fixed-normal study (3/6, rejected). Area normals vs a local compatible root blend are compared with the independently held original authored normals. Mean angular error 6.005° → 5.553°; held-light pixel error improves only 1.86% / 2.33%. The actual geometry, existing contact pairs, silhouette and protected corners remain fixed. Broad authored shading is visibly smoother; local transfer alone is insufficient. See [actual comparison](actual-barbara-normal-comparison.jpg), [source-free receipt](receipts/barbara-normal-actual-aggregate.json) and [method protocol](code/barbara-normal/protocol.md).

```sh
python run.py --study barbara-normal --stored-results
python run.py --study barbara-normal --blender /path/to/blender \
  --barbara-fbx /path/to/authorized/source.fbx --workdir /path/to/new/external/study
```

Blender 4.3.2 uses the existing exact shared source inspector. `--scope diagnosis` runs preflight/candidate/freeze; default `--scope all` adds the actual held evaluator. The author clean-replayed actual source preparation and candidate artifacts byte-for-byte, and independent QA reproduced the original held metrics. Original frozen source lineage and input identities are recorded in `receipts/barbara-normal-*`; the private original mesh and measured normals remain external.
