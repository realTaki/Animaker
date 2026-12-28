# Q9/e5 — Actual native glTF animation export/reimport fidelity

Question: does the pinned EL4CTEO/blender-skills 2.1.3 export + re-import
workflow preserve actual Animake character geometry, skin, morphs and animation?
Actual native original Pilot R194 GLB SHA
e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775,
34 meshes, 197 nodes, seven native skin definitions, 29 original skeletal
animation clips, actual original 14 three-key blink meshes and one native
Lips_part FACE shape key. No third-party game source, synthetic model or
production asset modification. Blender 4.3.2 CPU already available.
Exact official MIT upstream immutable d26a1324ab74b5e1b952b1f7d5e776231d3aae8e
export_asset.py fd0445ed3078e02a82a59098ce5acc5acb046032995d2bf1679d5aa80cdb7226,
check_export.py d9f31444456f5092e908d7624ca09e52ed984ac481ed2a64636018e14dc2fed8.
No host installs. Source import-only preflight actual glTF loaded 34 meshes
plus one non-scene Blender helper, one armature158 bones, 29 NLA tracks,
all original morph names. Runtime lacks Action.slots/layers; actual 4.3 importer
actions are legacy fcurves. Export operator supports the documented
export_anim_single_armature flag and original GLTF_BASE option names.

Arms: A is exact native R194 ordinary binary plus a single standard glTF
external *test animation* containing actual previously authored native morphs
only. No original bytes/scene/clip removed. Test clip Q9e5_BlinkJaw runs at
times [0,.15,.30,.45,.65,.85,1.0] seconds; existing three blink keys are
activated individually [0,1/3,2/3,1,2/3,1/3,0]; existing Lips_part weights
[0,.25,.5,1,.5,.25,0]. Standard weight animation, actual geometric native
morphs and same source fixed eyes/skin. All 29 original clips retained.
B0 direct original upstream plain gltf export (actual explicit all imported
scene mesh/armature/empty objects, not any non-scene helper). Record genuine
error if it cannot run, no fabricated artifact. B one documented
version-compatibility fallback export_anim_single_armature=false, same upstream
exporter and source import, all original options/scope otherwise identical.
No source mutation or second rescue after seeing output; record runtime,
bytes, actual scene selection, resource summary, exact errors. Since upstream
check_export v5 action.layers API absent, record pristine check error; optional
narrow 4.3 compatibility adapter counts nonempty Action.fcurves, with the
original resource and geometry verifier otherwise intact. Direct native
glTF parser and ordinary independent consumer are primary fidelity evidence;
upstream checker acceptance alone is not success.

Evaluate original + B actual export/reimport:
1. Inventory exact mesh-node identity, primitive triangle counts, texture/image
bytes, material/extension semantics, skin joint and morph name bindings, all
30 clip names and targets, timing/frame ranges. Distinguish identical byte
prefix/index order from permitted index reorder, vertex splitting, image
re-encoding. Resource loss or unmatched binding explicitly fails. Match
within same semantic mesh (not a closest whole-body point cloud). Position
correspondence based on actual neutral rest world coordinates nearest
within .10mm; permit multiple seam splits only when coincident and equal
recorded source attributes. Require both directional neutral correspondence,
per exact semantic mesh, no cross-mesh substitution. Track that correspondence
through sampled poses, do not recompute nearest on each pose. Report unmatched
parts, ambiguous same-coordinate groups (do not silently count as identity),
corner UV/skin/morph attribute differences and texture bytes. Verify source and
result morph delta arrays in corresponding rest coordinates, normals and
weights/support per named joint where possible. Resource-name changes
explicitly reported even if compatible alias can allow metric comparison.
2. Native actual pose evaluation roster: all source parts at neutral then
existing actual Idle_Look, Walk_Loop, Jump_Land, external actual morph clip
Q9e5_BlinkJaw, each at source normalized times [0,.125,.25,.375,.5,.625,.75,.875,1].
Sample explicit Blender re-import and ordinary standard Three.js loader where
available. Direct native standard glTF trajectory using stored matrix/TRS,
skin weights and POSITION morphs, animation sampler interpolation. Match exact
clip names first; if lost, separate diagnostic one unique source-prefix
alias without pretending binding fidelity. Fixed original source seconds;
report clipped durations and no valid comparison if missing. Original glTF
rotation channels normalized SLERP, LINEAR translations/weights, STEP if stored;
support no invented missing poses. World metres. Max/RMS tracked position
error per part and both directions; gate every matched part .5mm max and
.10mm RMS, neutral .1mm max, clip duration <=one original 24fps frame,
same 30 logical bindings and raw mesh/triangle/UV/skin/morph material coverage.
Independently note authored native actual baseline itself can have local
contact defects; this is preservation test not art or collision-free guarantee.
3. Same fixed-camera ordinary GLTFLoader renders actual A and B, matching
available source clip time samples: neutral and peak actual blink/jaw;
full-body Walk at midcycle; head Idle_Look at source midtime and both front
and oblique. Actual local camera in source units. No visual shape invention
or edited skin/material. If output misses clip bindings, explicitly show
rest-only or unmatched arm, never fabricate missing poses. Report actual visual
color/motion drift. No new GPU or external service. Stop at one compat
fallback. Store one actual study, source-only scripts/results/figures;
raw GLBs/role geometry private. 
