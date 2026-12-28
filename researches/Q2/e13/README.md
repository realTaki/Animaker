# Q2/e13 — Actual Manju anatomical modules (bare-head engineering comparison)

**Technical module/morph demonstration; whole-head art rejected. Hair deferred.**
The user requested independent sheets of hair, separate ears, genuine eye/mouth openings, actual eyeball, teeth and tongue. This stage deliberately completes and assesses the bare-head components before hair can hide them. It does not claim to deliver a finished role.

## Actual cases and comparable scope

- Historical **A**, R85 ordinary complete role (SHA256 bb2fb4fe3984f2419f7bbef62568c39b30a0d54bcc6c86a0d5d8a37462eb4de2), was built whole-head-first but already has substantial separate eye, face/hair and ink modules; no pure monolithic control. Actual main skin has 16,952 triangles, two closed scleral solids 2,448 each, an opaque old oral cap, integrated ear skin; historical hair had 72 ribbons and closed scalp cap. It has original Blink and Mouth clips but no skeleton/skin.
- **A+** (a4bf2adc0c1a60b170662bfded18253154a91bb38e3fbf0a91707e722af303ba) retains the existing head positions, indices, morphs, attached parts and remaining role, removes the old oral cap from the scene, and retrofits the same real oral cavity, upper/lower teeth, and tongue modules on its actual 32-point inner mouth rim. The historical sculpt and richer fixed color style are not intentionally weakened.
- **B** (5d2194ba3e235759cd160bf95c5d1cf03f1a4d6d9d6746198646db43b24b4610) starts from the actual original unfit native complete head R3 (8b5215bf51d5339b953f0c3cfb18967c289df828c81cb9e21ef8aa1dae9835fe; role study `tasks/manju/studies/native-complete-head`). Physical anatomy uses real shared boundaries, independent external ear nodes, a true eyelid membrane rather than moving the whole optical sphere, two closed 598-triangle stylized globes, a 62-point moving mouth rim and recessed connected oral chamber, independent six-element upper/lower rows and tongue. The original optical pigment bytes are exact; only 72 old procedural mouth-pigment pixels removed, no source picture baked. The historical clip timing is copied to actual four morph targets. There is no skeletal-animation claim.
- Both use existing user-generated Manju source video and the same approximate historic registered 6 cameras (frames 0,45,86,115,138,176). Source yaw is an estimate, not a known 3D camera or motion truth. No novel held angle; historical views and original references only. No paired expression targets available. A+ versus B is comparative engineering evidence, not a randomized equal-resources causal estimate.

## Factual results (direct standard GLB binary and ordinary viewer)

| Metric | A+ | B |
|---|---:|---:|
| Actual structural core triangles | 22,768 | 11,774 |
| Actual coordinate-welded vertices in core | 11,525 | 6,025 |
| Actual strict neutral intersections | 704 | 0 |
| Actual strict near-closed blink | 620 | 0 |
| Actual strict combined near-blink / wide-mouth | 620 | 0 |
| Actual strict all 18 sampled rest/morph states | 620–704 | 0 |
| Mean source/actual foreground upper contour symmetric distance | 2.509 px | 4.214 px |
| Mean upper foreground IoU | .95914 | .93598 |

A+ physical scope is main head, two scleral solids and retrofitted actual oral modules, excluding old cosmetic ink/highlight/outline, hair and clothing. Its sampled strict pairs are sclera/head only. They include actual overlapping original ocular surfaces, not a universal conclusion that intentional overlaps are unacceptable; no new oral strict pairs. B includes all anatomical primitives. B reduces core triangles by 48.287%, but that is not a claim of equal aesthetic fidelity or further completed role mesh reduction. Actual strict noncoplanar triangle testing does not certify tangencies/near-contacts or continuously swept collision freedom; only the specified 18 sampled weight states. B degenerate and tested front-projected reversal counts zero; mapped shared-coordinate seam gap zero. Welded physical skin/cavity carrier boundary [78 neck,70 right eye,70 left eye], wrong/nonmanifold edges zero. The outer mouth is a genuine opening; joined recessed cavity closes the shell internally. Closed globes each 301 V/598 T, correct oriented edges and positive volume. All original rear/neck/ear rest positions and original orbital skin retained.

B actual neutral/half/near real eye aperture XY area each .01779515/.00516336/.00184406 H²; ~71% then ~90% geometric aperture reduction, not exact visible-pixel count. Mouth actual physical rim neutral width/height .038/.00508H, small .04465/.013H, wide .05130/.021H. Native standard GLTFLoader / AnimationMixer real normal/color pose captures included. Old and new have actual real Blink/Mouth motion, no crossfade or view-angle mesh swap. A+ original whole role was not fully audited; actual body/hair excluded. Independent one-ear edit uses real B neutral direct GLB coordinates: moved715 of817 ear_R points by at most .006H, 102 shared ear interface points fixed, all other positions exact, no added strict pairs/degenerate, min changed normal dot .993515. This is one bounded geometric edit audit, not a second promoted asset.

Visible attachment failures persist despite physical correctness. Compared to actual source, B front nose/mouth and eye/brow still plastic and flatter, oblique/side iris too wide, jaw blunt, face/rear shade seam hard and ears read as pale cups. Tiny source-inspired mouth line means separate teeth/tongue cannot be called naturally visible in ordinary opened poses; isolated pieces look bead-like. B side profiles improve some source contour distances but oblique f45/f115 strongly regress. The ordinary actual A+ pigment and silhouette are materially closer to reference. Same lighting actual clay clarifies geometry. This is not an art acceptance or a reason to replace production assets. No hair demonstration or further geometry variant under this stage.

Original B1 (9694T) had actual strict intersections neutral71, near187, wide134, combined250 and front projected reversals. Frozen B1 receipt/source retained. One structural repair made eye outer rim stationary and incorporated a real moving pose-compatible lid membrane; interim old compact mouth chart still had face/lip 4/16 strict pairs. Larger real fixed support loop and shared moving surface fixed both. The original and interim failed evidence remain; no fitted-result deletion or source retune. B final direct physical evidence all18 pass, source/visual rejection remains final.

## Real figures and receipts

- `actual-source-comparison.jpg`: source frames, A+, B, actual clay, actual visible indexed wire and real projected contour overlay from ordinary original capture. The figure compares real face geometry with actual user source. Background threshold (delta>8/255) on the actual frozen clay screenshot derives foreground silhouettes; no semantic-ID capture claim. ROI y25..308 excludes collar/lower anatomy unknown. Later optional ID capture launch could not run due PHX snap Chromium process tracking failure on two attempts; exact original ordinary static, pose, and isolation images were already successfully captured and their raw PNG hashes remain in browser receipts.
- `actual-motion-comparison.jpg`: historical timing and actual standard loader poses.
- `actual-modules-comparison.jpg`: same actual geometry at unmoved anatomical position, visibility isolation only to demonstrate holes, independent closed globes/lid and actual cavity/teeth/tongue/ear geometry. The two visible closeups are diagnostic, not a claim of whole-art acceptance.
- `B-decoded-physical.json` / `Aplus-decoded-physical.json` are actual binary vertex/index/morph checks. `actual-visual-receipt.json` contains real source/capture/board hashes and each actual foreground score. `actual-*.png.json` are the original actual standard loader/browser receipts. The original raw screenshot/GLB/NPZ bytes are not duplicated in this research tree.
- `protocol.md` and `repair-protocol.md` retain original staged scope, failure/repair hypothesis and actual gate definition.

## Replay

The original source is numpy2.3.5/scipy1.17.0/Pillow13.0.0, standard GLB decode, original canonical strict-crossing and planar-surface-cut helpers, and Three.js/minimal Chromium for optional actual rendering. The adapter uses original geometries and source refs; it does not invent stand-ins.
Reproduce the original Manju historical ordinary GLB via the pinned role production artifact (check exact SHA), and replay existing `tasks/manju/studies/native-complete-head/replay.py` for the exact R3 GLB and complete.npz after its existing native-Manju prerequisite. Provide the existing source-owned reference crop/mask study outputs (canonical video under tasks/manju/inputs/turntables). File contract checks pin actual inputs and dependencies:

```sh
python replay.py --repo /actual/animake --historical-a /actual/historic/baseline.glb \
  --prior-r3 /actual/complete-run/rear3 --reference-study /actual/source-study \
  --check-only
python replay.py --repo /actual/animake --historical-a /actual/historic/baseline.glb \
  --prior-r3 /actual/complete-run/rear3 --reference-study /actual/source-study \
  --out /new/empty/external/run
```

Optional `--render` uses the existing authorized standard WebGL renderer and same source cameras. The original `render.sh` supports `E13_CHROMIUM`, `E13_PROFILE_ROOT`, and `E13_PORT` environment configuration. Images from a different renderer/host need not be byte identical. The replay adapter was checked against all actual prior source/dep hashes; original builders, actual physical auditors, original standard loader outputs and local ear audit were executed. No fresh fit or second candidate was run during packaging. No role model, raw geometry, NPZ, HJT assets, or private source images distributed; only research code, compact numeric receipts and representative user-source/actual ordinary comparison figures.

## Independent QA and cap-winding correction

The first actual standard GLB inspection found 96 same-directed edges on each tooth row and 24 on the tongue in **both** arms. The carrier and closed globes passed the scoped physical checks; the oral modules initially did not have consistent orientation. [The narrow follow-up](oral-winding-followup/README.md) corrects 216 cap rows per arm and derived normals only, with all POSITION and position morphs, UV, nonoral attributes and animation definitions exact. All 13 closed oral solids have positive signed volume and zero same-direction shared edges across the 18 existing sampled states. A+ still has 620–704 strict crosses; B still has zero, and all earlier images are **pre-correction**, not a newly rendered or artistically accepted result.

Independent actual native QA verified the original 800 AnimationMixer weights, six measured mask/contour rows, carrier loops 70/70/78, closed globes and bounded ear edit. The direct cap-only QA checked the allowed raw accessor/BIN spans and both actual geometry receipts. The frozen primary shape rejection stays unchanged. See the [current notebook](experiment.ipynb) for both stages. The only accepted replay adapter change corrects a shortened A+ digest to the full independently verified 64-hex SHA; the original handoff manifest pins the author's historical bytes.
