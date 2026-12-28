# Willow G18 original hair work in progress

This is the current original Willow groom authoring source and a separate art-stage reference for the complete character. The groom has 23 independently closed clumps, 16,560 triangles, independently tapered end topology and overlapping visible crown pieces. It uses the exact existing FB7 physical head as a read-only external input. Its portable stock presentation attaches to the exact 9f00 ear-pigment head. Keep the earlier full-role export as its own complete snapshot while the new head/hair assembly is refined.

## Actual method and limitations

- Original design video source frames F239/F319/F419 guide short fringe and profile. F599 actual rear body reference provides five outer S-wave double rails and staggered lower independent secondary curls. F559 provides actual side depth observation. Source camera angles are estimates, not calibrated 3D truth.
- One common physical upper boundary station chart coordinates the separate clumps; lower sections follow tapered true crescent profiles. Side-oriented leaves sweep depth, and outer bangs wrap behind the physical near-eye profile by continuous cross-section construction rather than per-vertex clamping.
- After actual stock rendering, gap-guided secondary rails fill persistent F599 interior undercoverage; local G17→G18 witness-specific offsets keep root/tip, topology, UV, and pigment. Exact head/self guards reject harmful local edits. Near-visible witnesses are conservative opaque z-buffer depth checks, not proof of an aesthetic defect or animation safety.
- G14→G18 strict hair/hair312→88, self31→18, head0→0. Near +90 iris visible78/246→246/246. Nominal F599 lower mask IoU .8047→.8205. Positive profile close outer contour MAE worsens4.09→12.82px; source close/body generation differs. Still provisional: rear tips are broad and angular, fine silhouette/strand layering and color need art refinement. Use the new assembly as a provisional artistic candidate for subsequent reference-led revisions.

## Replay

Use the registered Willow video and exact original head geometry from the separate [continuous face study](../semantic-face-patch/README.md). The required SHA-256 values and original input roles are in [inputs-receipt.json](inputs-receipt.json). A fresh external replay recreates the 12 source crops, original G17 and current G18 geometry, then the portable pigment GLB.

From repository root, with its existing Three.js r179 dependencies and Python NumPy/SciPy/Pillow/OpenCV:

```bash
python tasks/willow/studies/segmented-groom/replay.py \
  --head-mesh /path/to/exact/continuous-face-features-mesh.json \
  --head-glb /path/to/exact/continuous-ear-portable.glb \
  --out /path/to/new-groom-output
```

The wrapper uses the exact authorized task video by default; `--video` accepts another location containing those same bytes. It checks the head/video and shared strict gate hashes, preserves the author's original source files and existing Node dependencies, and compares all four output hashes. Optional original measurements and viewer code are in `src/`.
The checked dependency and strict gate versions reproduce the original numerical geometry. The generated GLBs and reference crops belong in the chosen external replay folder; retain the source and compact evidence here. For ordinary render validation, bundle `src/viewer_crossings.ts` using installed esbuild, create the self-contained HTML with `src/prepare_crossing_viewer.py G18`, and use a newly created isolated headless Chrome profile. `src/capture_local_cdp.mjs` confirms exact page URL, canvas size, actual embedded GLB SHA and optional exact head SHA prior to capturing. A stale profile was caught by identical screenshots from different candidate hashes and Chromium SingletonLock error; all reported reference and candidate captures here were regenerated fresh with exact loaded payloads. `src/viewer_bust.ts` is a 0/+45 small preview. `measure_rear_and_eyes.py G18` replays current actual silhouette and eye-coverage metrics after the stock screenshot. Historical comparison scripts expect G14 source evidence and are supplied as the exact measured role-local comparison provenance, not a second maintained authoring entry.

`source-relocation-receipt.json` maps original exact source hashes to portable source hashes, only explicit external path relocation. Evidence JSON contains actual source-derived aggregates with no raw external geometry arrays. The [public progress site](https://realtaki.github.io/animake/#role-willow) shows the actual current G18 0°/45° bust render, with the original 9f00 attached head identified separately from the newer bare head.

The independent [clean source replay receipt](evidence/owner-replay-receipt.json) records 12 exact decoded source crops and four exact historical authored/exported artifacts; the actual [stock appearance receipt](evidence/stock-capture-receipt.json) identifies the original ordinary-render evidence.
