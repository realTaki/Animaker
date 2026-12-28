# Actual Pilot personalized eyebrows — Q4/e4

**Result: source-specific eyebrow movement is more faithful in this matched
test, but both physical motion candidates fail; no production promotion.**
The original nine-panel ImageGen sheet is in the existing e4 inputs.
The source-neutral image is the exact registered source-0.png from Pilot's
[spatial cage study](../../../tasks/pilot/studies/spatial-cage/README.md),
not a panel of the expression sheet. The original baseline is the ordinary
R212-equivalent native Pilot GLB from that same study, with 34 meshes, 29 clips,
and rigid physical brow strips (135 vertices, 176 triangles per brow). All
reference images represent an artistic target, not exact 3D or true motion.

![Actual matched source / generic / personalized brow-only render](results/actual-comparison.jpg)

Nine frontal expression proposals registered to stable crown, ear and nose
marks (not brow, eyes, mouth); RMS 5.19–6.62 px; independent upper-skull
silhouette edge MAE 2.00–3.68 px. Non-target source drift remains; even the
gentle smile eyebrow is substantially higher than original neutral and many
source displacements are clipped. The legacy portable brow has no nine
emotion presets; the generic arm is an explicit predeclared conventional
comparison, not fabricated legacy animation. Both use exactly the same
physical surface-rebind, displacement limits and three low-frequency controls
per brow; the personal arm uses the corresponding measured neutral-anchored
2D deltas. Six logical held stations per brow are not fit; these are
within-arc tests on the same nine expressions, not new independent images.
Source-only manually read eye aperture and mouth gap are recorded as
approximate contextual observations, not fitted, physically evaluated or claimed.

| Actual outcome | Generic | Personalized |
|---|---:|---:|
| Training arc mean (36 points) | 16.97 px | 9.36 px |
| Held arc mean (108 points) | 15.87 px | 8.69 px |
| Held arc median | 14.66 px | 3.17 px |
| Controls hitting displacement bound /18 | 0 | 15 |
| New Face crossing rows /144 decoded nonzero rising eye states | 141 | 144 |
| New self-crossing / projected flip / degenerate rows | 0 | 0 |
| Physical gate | FAIL | FAIL |

Both original native neutral brows already intersect the head (11/9 strict
pairs); their negative min face-depth residual is −0.245/−0.378 mm.
The direct one-target path produced new face contacts in 105/108 sampled
interior states. Four quarter morph targets per expression followed the
prelocked fallback. Both arms still fail; the personal anger also intersects
the stationary raised lid crease (11 new strict pairs). Standard GLTFLoader
renders both real animated heads. The original BIN prefix, original mesh
attributes/indices, materials, 7 skins, 197 nodes and 29 old clips remain exact;
nine actual brow-only clips were appended (36 POSITION/NORMAL targets per
brow). Browser AnimationMixer all 162 per-arm brow pose checks reproduce
weights exactly and world centers to <7e−16 m. At neutral ordinary RGB
140,400 pixels differ at one pixel (19 channel levels); solid geometry is exact,
not claimed pixel-identical. Raised brow movement visibly better approximates
the requested sad/determined/anger/skeptical arcs; joy and surprise remain far
from target due the motion cap, all original eyes and mouth remain static.
No actual new oblique expression target exists; +/-40° renders inspect true
3D geometry and semantic visibility, not source error.

![Actual held oblique rendering](results/actual-held-oblique.jpg)

The original exported return is a direct linear full-morph-to-neutral
trajectory, not the intended reverse-quarter itinerary. This is explicitly
retained and not described as a fully checked physical animation. The
authoring linear-path diagnostic already fails and the decoded rising-path
gate fails. No whole-trajectory collision or expression art claim.

## One structural positive-clearance repair — infeasible

A separately locked follow-up uses the same source movements, same original
neutral stroke XY and identical existing physical triangles, and requires
positive actual support: 0.20 mm initial face lift, 0.05 mm clearance to
overlapping visible front surfaces, at most 0.55 mm extra lift (0.75 mm at
vertices). For each eye across both arms, a joint linear program selects
minimum total nonnegative scalar lifts at common neutral and all quarter
knots. Exact extrema of depth difference within planar 2D triangle-overlap
polygons yield constraints at 17 actual path weights. The positive
clearance cap fails on both eyes: only personalized anger is infeasible;
at its endpoint, minimum gaps against true raised-lid-crease facets are
−0.788 and −0.589 mm (required extra lift 0.838 and 0.639 mm). All other
sampled raw constraints require at most .409 mm extra. Unbounded diagnostic
minimum-total-lift solutions peak at 0.850/0.730 mm extra, exceeding cap; on
top of the 0.20 mm initial distance this would lift the stroke >1.05/.93 mm.
Thus no repaired GLB or new animation is emitted. The original evidence is
unchanged. This isolates a meaningful coupling issue; brow position alone
cannot be personalized to all source targets while keeping the current lid
crease stationary and satisfying the declared attachment/float limit. Future
coupled eyelid/eyebrow geometry or explicitly coordinated motion is a new
hypothesis, not a result here. No threshold change or additional variant.

## Reproduction

Provide the original native baseline GLB (SHA debe36af… exact, from the
prior spatial-cage workflow) and the registered neutral source PNG
(dd6f4bc6…, same prior original source-0.png; stage from original role
video with the existing pinned spatial-cage procedure). Sheet is the
existing original e4 input SHA 8cf3f94e…. Use existing Python numpy/scipy/Pillow,
project Three.js/esbuild and optional already-installed headless Chromium:

    python replay.py --repo /existing/animake --baseline /exact/baseline.glb \
      --neutral-source /exact/source-0.png --work /fresh/disposable/e4 --no-render

Omit --no-render for true ordinary front/oblique color and ID capture using
local headless Chromium (no external site). The replay checks frozen actual
numeric/GLB receipts exactly. The recorded RGB image artifacts are actual
browser output; GPU raster may differ at some edges on replay. Existing
source and explicit portable path-adapter hashes are recorded in
results/source-provenance.json. Actual observed annotations, exact solver
checks, source comparison and held outputs are one current evidence set. No
raw model binary, original video, raw downloaded model or external weights
are included.


Original source handoff manifest SHA256: `c0eff5d1312112749e530a020267bad182a2286232e93f82a158533ef0f7732c`. The current executed reader notebook is maintained here; the current manifest verifies all archived files, including original source and measured results.

[Current executed notebook](experiment.ipynb) presents the actual measured stage and independent negative repair.
