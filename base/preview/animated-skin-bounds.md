# Opt-in animated native skin bounds

Use `AnimatedSkinBounds` from [animated-skin-bounds.mjs](animated-skin-bounds.mjs) only after qualifying a standard Three.js SkinnedMesh. A stock cached rest sphere can hide moving body parts in a diagnostic render. No-cull or valid exact per-frame bounds are the correctness baselines. This helper offers conservative mesh-local bounds from each joint's influenced rest positions, actual current finite affine transforms, and actual extrema of positive weight sums, rather than assuming weights sum exactly to one.

```js
import {AnimatedSkinBounds} from './animated-skin-bounds.mjs';
const optionalBounds = new AnimatedSkinBounds(skinnedMesh);
// On each inspected pose: caller applies Mixer, updates scene world and skeleton,
// then requests a bounds update before drawing that mesh.
const receipt = optionalBounds.update(); // {mode, reason}
// After an edit: mark attributes updated or invalidate and construct a new cache.
optionalBounds.invalidate('source edit');
```

Contract: four stored skin slots (at most four positive influences), finite real base and nonnegative positive-sum weights; all indices, including zero-weight slots, refer to existing bones. Valid affine bind/inverse-bind/current bone matrices, valid native skeleton and supported active positional morph attributes. Cached source must remain immutable; changes to attributes, attribute version, bone identity, bind/inverse bind, or explicit invalidation trigger a qualified exact stock fallback. Nonzero finite native morph influences trigger qualified exact fallback. Unversioned in-place edits cannot be detected; caller is responsible for cache invalidation and world/skeleton updates. A malformed mesh, invalid referenced joint/matrix/weights, nonfinite source/morph, or nonfinite stock result throws instead of being reported safe. Non-four-slot storage and custom shader displacement are outside the contract. Only the selected mesh's `boundingSphere` is updated; geometry, material, skin, native rig and `frustumCulled` stay unchanged. No default viewer activation.

[Q9/e4 original actual native continuation](../../researches/Q9/e4/animated-bounds-followup/outcome.md) compared fixed14 real native Willow/Pilot cases. Both exact dynamic and conservative policies matched no-cull visually; source scoped update speeds differed by role. The stricter shared guard implementation was separately replayed on the same14 real native cases, all four A/B/C/D policies. All56 RGBA digests and actual posed world Float32 digests equal immutable original; C/D all28 rows exactly pixel-match no-cull and enclose every actual vertex within1µm, actual21 active morph occurrences exact. The full private capture PNG SHA also matches the original, no duplicate raster distributed. [Scalar readback](../qa/native-view-helper-evidence/animated-replay.json), [replay adapter](../../tools/qa/replay-optional-native-view-tools.py), [analytic API checks](../../tools/qa/check-animated-skin-bounds.mjs). No new timing comparison or performance guarantee. Same actual source contract only; art/mesh/physical contact remain separate.
