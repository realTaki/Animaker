# Willow: optional physical relaxed-lid refinement

This is a revision of the already authored optional `CalmGaze` expression, not a change to the default eye, iris, pupil, white of eye, hair, body, or the other expressions. It is entirely in the role's explicit craniofacial authoring data. The runtime does not inspect a view angle, source frame, or camera.

## Design and exact provenance

- Prior accepted role: `cbdf12dc1934cd2ebf607d9fe8e786c5e62c227a`; explicit pre-bind source SHA-256 `e544b85dbf0c3ef1f88b831c5efa64932aa8e87d19d6fd0c103626b7c47d7967`; ordinary GLB SHA-256 `d930176e28ffb34fb78e628639938a0ff1d427bd4bb19ab6347f75052de478c4`.
- R48b explicit source SHA-256 `961e944c452050aa8ed3e538300b7baa7fd90d3a3278761410ea8cd4bd78d582`; ordinary GLB SHA-256 `ee1d336df09f7e7a79aa92e26ced736af98989f6f1f9f4eab5bd23b17a1c132c`, rebuilt from source.
- Original film frame 3 (0.125 s at 24 FPS, previous observation identifier 0.1), frame 132 (5.5 s) and independent frame 108 (4.5 s) have the relaxed, comparatively straight upper lid. Frame 0 upward gaze is an unchanged neutral control. These hand-drawn views have approximate registrations, not true calibrated 3D cameras. Raw references and true captures stay outside the repository.
- Previously the Calm eye used the physical Blink target at weight .22. The rejected R48a raised both lids' interpolation to .42: the visible fill became too short in two useful source observations. R48b interpolates the existing real neutral/Blink correspondence with lower lid .045, upper lid .42, smoothly blended across the neutral local eye center ±.012 m. The actual static iris and sclera surfaces do not move in this revision; the already authored eye-seat and expression binding remain.
- Only seven actual parts (head skin and bilateral physical eyelid ink, lid fold and brow) have revised absolute `CalmGaze` endpoints in the explicit record. The prior Calm endpoint is reproduced exactly before applying the new intervention; original stored relative GLB morph arrays are compared directly, never reconstructed by subtracting rounded endpoints. The low topology, 810 low and 12,362 high vertices, stable labels and other actual endpoints are retained. Calm remains a high-only expression, not falsely a newly sculpted low cage. Source-only authoring tool: `scratch/willow/tools/willow/reshape-authored-calm.ts`, passing the exact prior source/profile from the previous Git commit and distinct output and receipt paths, upper .42 and lower .045. The legacy procedural function is used only for optional reconstruction/equivalence checks; normal role loading uses the explicit authored record.

## Scope of actual validation

- Actual 215 skinned meshes, 1,198 stored mesh arrays, exactly 14 revised `CalmGaze` POSITION/NORMAL arrays; remaining 1,184 arrays, all materials, node transforms, actual inverse binds and 1,074 animation channels are exact. All changed position vertices are rigidly Head-weighted. No alteration to Joy, Blink, ClosedSmile target arrays or the default body/head/eye/eyelid. Ordinary `GLTFLoader` and `AnimationMixer` exercise 19 actual Calm targets; the existing neutral and other clips retain Calm weight zero.
- Existing actual physical eye collision check samples nine Calm weights from 0 to 1 and two combined ClosedSmile states: scope-specific head/eye strict checks zero. Combined mouth/head/jaw pairs all zero in three states, real 72 mouth and 128 neck opening vertices unchanged. Seven actual expression endpoints/combined states pass the visible face/eye/mouth vs 20 physical hair solids gate. These are discrete and scoped checks, not a claim that all role interactions or continuous animation are collision-free. Existing historical hair layers and ear-root contacts are not removed.
- Source box errors in approximate registered source-pixel coordinates, same physical camera/pose/expression weights: frame 3 1.188→1.035; frame 132 1.317→1.617 (regression); held frame 108 1.608→1.328. For fixed yaw families at each original registration ±3°, frame 3 gain 0.098–0.153 px, frame 108 gain 0.280–0.311 px; frame 132 worsens 0.300–0.367 px. Model upper visible-fill linear residual decreases in each of these nine camera / both-eye pairs. This is a geometric straightness measurement; native source pixel resolution/manual outline uncertainty limits precise reference-curvature comparison, and the small box errors alone do not establish likeness. Both illuminated illustrated and unmodified ordinary glTF PBR were captured in identical physical views, plus a seven-view ordinary Calm orbit. Frame-0 neutral semantic mask is byte-identical.
- New role still differs substantially from the source: upper lash silhouette, iris/pupil appearance, upward gaze and many hair/face details remain unresolved. Keep this as an optional relaxed expression, not an overall source-match claim.

## Reproduce

`npm test`, `npm run build`, `npm run export:glb` as usual. Against the exact prior ordinary GLB:

```sh
python -B scratch/willow/tools/willow/check-relaxed-lid-revision.py PRIOR.glb dist/willow-wardrobe.glb dist/relaxed-lid-delta.json
python -B scratch/willow/tools/willow/check-calm-export.py dist/willow-wardrobe.glb dist/calm-audit.json
python -B scratch/willow/tools/willow/check-calm-mouth-preservation.py dist/willow-wardrobe.glb dist/calm-mouth.json
python -B scratch/willow/tools/willow/check-fringe-expressions.py dist/willow-wardrobe.glb dist/calm-fringe.json
```

Source shape/held-out observations and registered camera policy: `scratch/willow/profile/calm-view-observations.json`. Use a standard GLTFLoader plus real pose/camera comparison; do not substitute generated pictures or the project-only ink pass for an ordinary asset test.
