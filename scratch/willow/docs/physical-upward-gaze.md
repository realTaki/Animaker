# Willow: independently controlled physical upward gaze

`GazeUp` is an optional authored optical target, with an ordinary glTF `Upward gaze` clip and a no-Clay preview slider. It is not a camera-conditioned shape, a skin deformation, or a camera-dependent texture. The existing role eye is a stationary curved optical chart; this is a verified glide of the actual optical layers on that chart, not a full spherical eyeball rotation.

## Authoring

- Prior accepted role commit `d2ba22ce5ee732998ab00fc48ca16fbccaca4a95`; ordinary GLB SHA-256 `ee1d336df09f7e7a79aa92e26ced736af98989f6f1f9f4eab5bd23b17a1c132c`; prior explicit source SHA-256 `961e944c452050aa8ed3e538300b7baa7fd90d3a3278761410ea8cd4bd78d582`.
- R49 explicit numeric source SHA-256 `4c75a2549c86d8cbb9440c3fdaea911f49ed0fad8b839c567b2a435f91dfbe52`; actual ordinary GLB SHA-256 `7d1702b0956cbe0b4d1ba5a4ac9c8a62ab9d46b63f5872ddcb0d6b8b071a4684` (17,491,396 bytes / 215 skinned meshes / 13 actual clips). New source is stored with the original low and high indexed topology and existing high-only shape semantics.
- Ten actual physical optical pieces move together (bilateral iris limbus, colored iris, pupil, lower iris blush and glint). For each true existing vertex, move up 6 mm in the fixed local eye-seat coordinates, recompute the corresponding chart depth difference, retain the existing layer separation and actual indices/vertex colors. This is 7.32 mm vertical travel after the role's fixed head bind scale. The closed-seat guide is the existing role-specific source function used only by offline authoring; the actual published model consumes the explicit shape arrays through the same authoring loader, never the seat-generation function. White eye, eyelids, head, ears, mouth, rig and hair stay unchanged.
- Probes at 3, 4.5 and 6 mm and .25/.5/.75/1 weights were checked against actual pre-bind indexed elements. The chosen 6 mm source probe had 380/392 limbus and 386/392 iris vertices over the true white-eye patch per side, the remaining 12 and 6 respectively physically behind the actual nearest skin; all other moved vertices over actual white, zero unsupported vertices. The actual standard exported mesh gates below are separate from this per-vertex support check, and are the promotion evidence.
- `scratch/willow/tools/willow/author-gaze-up.ts` reads the exact previous explicit source (use the prior Git commit), copies existing optical parts, and appends true absolute GazeUp endpoint records. It preserves all older authored arrays and rebinds no unrelated face feature. Replaying from the previous exact source and independent legacy-equivalence check reproduce the new numeric authoring source. The existing `GazeUp` target and clip in the exported GLB are independent of the preview.

## Verification and limitations

- Ordinary glTF stored data: all 1,198 existing mesh arrays exact, 20 new stored relative P/N arrays on exactly ten optical meshes, other meshes, material slots, actual node transforms/joints and inverse binds exact. Old 12 actual clips' 1,152 named semantic tracks exact, 20 new explicit zero weight tracks in old clip output columns; new clip has ten active GazeUp tracks. All new target position vertices weight Head=1. The real standard GLTFLoader/Mixer evaluates only those ten meshes moving in the new clip and every old clip has zero GazeUp. No frozen rest topology or default expression changed.
- Actual geometry gates on an immutable ordinary GLB: nine standalone weights 0,.125,...,1; three sampled combinations each with Blink, CalmGaze, Joy and ClosedSmile; three extra combined full calm/closed smile, true small Joy+blink, and closed-lip eye smile. All 24 sampled states have zero strict crossing in the defined domain (ten optical entities against each other, the actual head and other eye entities, and 20 physical hair solids). This is a discrete actual-pose check; arbitrary combinations, continuous trajectories, coplanar contact and unrelated body/hair interactions are not certified.
- Real renderer moving the same actual physical pose in six fixed approximate source frame-0 camera alternatives: both visible pupils move upward 1.512–1.749 source-half-resolution px from gaze 0 to 1. Frame 0 is a hand-drawn upward pose, not a calibrated scan. We demonstrate actual gaze visibility/continuity and seven true ordinary PBR orbit directions without a view-specific switch; source eye proportions and upward appearance, the earlier fixed underjaw mark and other head/hair likeness remain unresolved. This is a new usable local animation control, not an overall source-match claim.
- Actual no-Clay preview runs the Look up slider 0→1→0 at identical standing pose and camera; 822 visible pixels change and original image restores exactly. Default old behavior remains.

## Reproduce

`npm test`, `npm run build`, `npm run export:glb` generate the actual standard asset. Independent checks:

```sh
python -B scratch/willow/tools/willow/check-gaze-up-preservation.py PRIOR.glb dist/willow-wardrobe.glb dist/gaze-preservation.json
python -B scratch/willow/tools/willow/check-gaze-up-export.py dist/willow-wardrobe.glb dist/gaze-crossings.json
# Run on a frozen ordinary GLB path if export is happening concurrently.
node_modules/.bin/esbuild scratch/willow/tools/willow/check-gaze-up-loader.ts --bundle --platform=node --format=esm --outfile=dist/check-gaze-up-loader.mjs
node dist/check-gaze-up-loader.mjs dist/willow-wardrobe.glb
CHROMIUM_PATH=/path/to/chromium python scratch/willow/tools/willow/check-gaze-up-preview.py dist/willow-wardrobe.html
```

Reference media, actual render files, model exports, QA dumps and internal receipts remain outside Git.
