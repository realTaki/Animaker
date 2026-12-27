# From procedural seed to editable mesh

The original R7 (9835951) model remains the default and its exact position
hash survives this experiment. The scaffold is useful as an initializer,
not a claim that a few profile parameters can encode anime anatomy.

## Observation protocol

A genuine full turn of the generated reference is the preferred input;
otherwise request at least eight views, including both sides, obliques and
rear. Truly unavailable angles are reported rather than synthesized by
mirroring. Identify the pose from observable landmarks, silhouettes and
camera geometry. Fit a single 3D head and one coherent physical tilt;
an independently de-rolled picture is diagnostic, not independent
per-view ground truth. Eye-line roll in frame 0 was -6.262° in image
coordinates. Rigid rotation produced residual -0.060°, but the central
nose, mouth and chin are offset from the eye midpoint. This generated
image is not a calibrated projection.

The raw-video fit uses frames 0, 42, 63, 78, 138 and holds out 30, 48, 90.
The fit estimates one pitch, roll and scale, plus plausible yaw and small
framing translations. It does not change a vertex for a camera. Ear and
neck occlusions are excluded from head-only comparisons. The 70 coarse
deformation controls optimize visible left/right edge positions rather
than their distance apart. Adding the measured eye-axis constraint
keeps the fitted roll near 5.95° (pitch 2.50°). Prior camera-only roll/shape
solutions were ambiguous and their lower errors are not accepted.

| Measurement | Seed | Sculpt |
| --- | ---: | ---: |
| Analytic fit edges, 5 views | 0.870% H | 0.552% H |
| Analytic holdout edges, 3 views | 0.872% H | 0.393% H |
| Re-measured WebGL edge pixels, fit | 1.118% H | 0.837% H |
| Re-measured WebGL edge pixels, holdout | 1.018% H | 0.614% H |

H is observed crown-to-chin length. These are mean absolute edge position
errors, not likeness percentages and unlike the earlier width metric.
The back view is worse, so there is no claim of an all-view match.
Holdout angles use the same fixed shape and common pose; their framing/yaw
alone are estimated.

## Interfaces recommended for Animaker

1. **Base topology.** Store/version an indexed mesh with semantic edge loops
   and shared vertex slots. Production topology should have actual eye,
   nose/lip, jaw, ear-root and neck loops. The dense periodic R7 grid is
   deliberately not production topology. The new lower skin forms a single
   physical head-neck surface with distinct connection stations.
2. **Character mesh data.** Explicit low-poly vertex coordinates and faces,
   rather than one generator per character. The file head-neck-coarse-seed.json
   is an original editable starting asset, independent of the seed generator.
   Stable semantic slots make jaw/neck edits transferable, not identical.
3. **Refinement.** Generic Catmull-Clark on explicit vertices (open basal
   neck boundary, closed crown), then coarse-to-fine vertex sculpt constraints.
   Re-render actual fixed geometries from the same calibrated view throughout;
   preserve held-out observations and compare silhouette overlays plus facial
   landmarks. Each stage is an editable mesh, not a camera compensation.
4. **Parts/anchors.** Ears, eyelids, curved whites, iris, mouth marks, hair,
   cloth and neck/shoulder rig are independent physical parts. Their roots
   must attach to the current mesh. V2 check found a floating-ear defect
   and repaired it: each pinna now has 21 of 66 sampled points embedded
   and 45 visible; sclera clearance about 0.003--0.0094 H and attached mouth
   line clearance 0.003 H. Head-to-neck has one indexed component and
   21,291 vertices, 42,000 triangles in the dense diagnostic surface.
5. **Export.** The reusable indexed-surface boundary separates topology
   and UV indices from the character XYZs. Seed and sculpt share topology
   but different explicit vertex hashes; GLB was independently read back
   using GLTFLoader and its positions were byte-equal to the XYZ output.
   An explicit mesh does not need a procedural generator at runtime.
6. **History and limitations.** Source images and videos remain private and
   out of Git. The R7 seed and connected sculpt remain separate opt-in
   experimental states. Garment fit, ear shape, especially gaze/eyelids
   still require artistic refinement; no likeness guarantee is implied.

## Reproduce

Install repository JS dependencies and Python NumPy/SciPy/Pillow/Playwright,
Chromium and FFmpeg. Pass the already supplied local silent reference MP4;
none of these programs downloads media.

    node scratch/manju/tools/manju/check.mjs
    node scratch/manju/tools/manju/check-joins.mjs
    node scratch/manju/tools/manju/check-connected.mjs
    node scratch/manju/tools/manju/export-coarse-cage.mjs /private/coarse
    node scratch/manju/tools/manju/export-sculpt-asset.mjs /private/mesh --connected
    python scratch/manju/tools/manju/front-calibration.py /private/bare.mp4 /private/neutral-front.png /private/calibration
    python scratch/manju/tools/manju/fit-quad-cage.py /private/bare.mp4 /private/fit --max-evals 32
    node scratch/manju/tools/manju/build-calibrated.mjs
    python scratch/manju/tools/manju/capture-calibrated.py /private/bare.mp4 /private/fit/fit-report.json /private/calibrated
    python scratch/manju/tools/manju/measure-calibrated.py /private/bare.mp4 /private/calibrated
    python scratch/manju/tools/manju/capture-connected.py /private/bare.mp4 /private/fit/fit-report.json /private/connected

The connected state uses the fitted upper cage plus explicitly authored
lower loops; the semantic low mesh is an editable starting asset, not the
final artist-sculpted production character.
