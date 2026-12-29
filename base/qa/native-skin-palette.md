# Optional native palette compaction

Use the offline repacker when a qualified standard GLB stores many duplicate skins with the same ordered global joints, skeleton and exact inverse bind matrices. It groups the actual positive-joint unions into at most 32 palettes, each of at most 128 joints, and rewrites local indices, preserving positive global joint/IBM associations, slot order and weight bytes. Zero-weight slots become valid local index zero. Only obsolete unreferenced old joint/IBM accessors and buffer views are removed; all retained view bytes are checked. This is serialization, not mesh LOD or influence truncation.

```sh
python base/qa/native_skin_palette.py SOURCE.glb NEW.glb
python -B base/qa/test_native_skin_palette.py
```

The pure API `compact_native_skin_palette(glb_bytes)` returns new bytes and an aggregate receipt. The CLI exclusively creates the output, without overwriting either source or an existing result.

### Qualify the supported input

The contract deliberately covers one embedded GLB2 buffer, ordinary indexed triangle primitives, finite supported accessors and standard animation references, embedded PNG/JPEG, the observed empty unlit material extension and explicit known semantic metadata. Each skinned mesh must have one primitive and one owner node (including any unskinned references), valid four-slot unsigned JOINTS_0 / stored Float32 WEIGHTS_0, finite nonnegative normalized weights, valid zero slots, and the same ordered unique joint/skeleton/exact finite invertible affine IBM domain. Unsupported extensions, sparse or unknown reference layouts, second influence sets, malformed arrays/binds and shared skinned meshes require a separate compatible method. The repacker is not a universal glTF validator or custom shader adapter.

### Actual source-backed replay

[Q9/e33](../../researches/Q9/e33/experiment.ipynb) recorded 7/7 narrow technical gates. On the same actual Willow/Pilot native sources the optional implementation emits both exact prior B GLB hashes (215→2 / 7→1 skins; 125/51 and 125 joints). All 14 direct native poses have actual world error 0 m; all 28 ordinary source/B RGBA and world records match the original capture, including actual active morph states. The official strict validator's actual diagnostics/nodes/summary match the original, excluding output path and run timing. Skin quota errors disappear, but both source and compact files still violate the unchanged vertex/index quotas. The Willow and Pilot file reductions are 16.97% and 0.304%; matrix capacity is not total runtime memory or a general performance promise.

See the [actual replay receipt](native-skin-helper-evidence/palette-replay.json). [Replay entry](../../tools/qa/replay-native-skin-helpers.py) accepts the authorized private historical study, actual original role GLBs and existing official validator/browser. It creates local private output and confirms original hashes. Use the companion [qualified class-sum function](../rig/equivalent-skin-weights.md) only for a separate many-influence problem. This module is opt-in: no exporter, viewer, role or shader default changes.
