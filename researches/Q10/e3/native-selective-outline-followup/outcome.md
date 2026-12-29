# Q10/e3 — selective visible-owner native outline continuation

**Technical result: 9/9 locked gates pass on two real, frozen, opaque native roles; not independent artistic acceptance.**

Why: Original Q10/e3 showed that generic screen-space depth/normal lines close gaps but add unwanted eye/detail ink. Can owner-aware suppression retain actual strong geometry edges without imposing ink on already-authored optical features?

One matched held comparison, no model edits or fitting:
- A: competent original-style generic screen rule, depth jump >1% physical head height OR geometric normal turn >50°, plus exterior lines.
- B: keeps the same exterior plus all >2%-H physical depth edges. For unprotected visible owners A's 1%-H depth edge remains, but normals need a distinct owner or >0.25%-H depth step. For either protected owner retain only the >2%-H depth step. Protection is actual opaque optic/mouth/authored-detail part membership, not artist-inferred hidden semantics. Same mask dilation, camera, RGB composite, geometry and shader inputs.
- Actual ordinary standard GLTFLoader Three r179/SwiftShader on PHX CPU, all 215 Willow +34 Pilot actual explicit native owners, no transparency or alpha cutoff. Real rest independent triangle ray qualification 102/102 and76/76; max linear depth errors .1388/.0797mm; min normal dots .99952/.98485. Per-camera actual foreground owner/depth masks and stock background exact.

19 fixed held cases, 640² data → 320² output. Four static per role (two scales plus oblique), genuine Willow Natural blink sequence (five actual native clip times) and Joyful smile, Pilot's four actual authored morph states and Idle_Look native clip. Actual physical scale and camera provenance are recorded. No morph geometry changed. Pilot mouth is inseparable native combined Face pigment; mouth-specific protected-owner claim does not apply there.

| Actual held fine-pixel count / metric | A | B |
| --- | ---: | ---: |
| Exterior recall (26,346 true pixels) | 100% | 100% |
| Strong physical depth recall (79,008 true pixels) | 100% | 100% |
| Far-from-allowed-edge false ink | 17,649 | 7,257 |
| False ink near visible optical/mouth zone | 333 | 3 |
| Added ink on visible optical/mouth owner | 11,663 | 4,276 |
| Pooled false-ink fraction of own line pixels | 3.22% | 1.50% |
| Median outside line width (output px) | 1.0 | 1.0 |
| Unsupported Willow blink mask toggles (4 adjacent pairs) | 0 | 0 |
| Median CPU detector time (ms, descriptive) | 23.54 | 26.47 |

All-pixel false count falls 58.88%; near optical zone falls 99.10%; overlap with actual visible optical/mouth pixels falls 63.34%. Willow total false count 6320→4144 (−34.43%, **not** individually ≥40%; the locked threshold was pooled with no role regression), Pilot 11329→3113 (−72.52%). Willow optical/mouth-zone count167→0, Pilot166→3. G1 opaque source alignment, G2 99.5% exterior, G3 95% relative strong depth with per-case floor, G4 pooled40% false reduction, G5 pooled50% optical-zone false reduction, G6 pooled20% optical owner overlap reduction, G7 ≤.25px width change, G8 no increase in unsupported actual blink toggles, G9 all original fine-resolution native RGBA outside each ink mask exact (before the identical LANCZOS output filter) all pass. The actual clip is not static: 0/8/8/8/0 active native morph meshes and per transition 759–3464 optical-owner pixels change, 446/390/630/726 B outline mask pixels change. The temporal proxy is limited to same-camera adjacent frames and actual visible change support, not motion capture or artist ground truth; zero→zero is stability, not improvement.

Actual visual board: on Willow's light hair B removes several dotted/false hair tracks and avoids thickening the authored mouth into a black spot or ringing the smile. Pilot's dark hair remains comparatively subtle; the source's genuine authored brow/eye details persist, but strong geometric nose/profile/eyelid and neck ink still looks heavy on some views. This confirms usefulness of a selective diagnostic option, not that every absent stroke was artistic noise: the geometry threshold may consider valid mouth/eyelid line pixels and some desired same-owner smooth curvature strokes can disappear. No blind human preference, no alpha blend/mask evidence, no universal engine proof, no source model improvement claimed.

## Replay and optional helper
Source identities are actual user-owned role exports. Original source GLBs and 21 raw frame NPZs and each score mask are private existing artifacts; not included in this source-safe packet. See exact source paths/hash, native owner map, capture/raw SHA receipts and prereg locks. Main scoring is locked compare.py. Separate optional `selective_outline.py` extracts **exact** B and rejects malformed/unaligned buffer shape, invalid scale, protected background, non-unit normal. Tested on all19 exact actual frozen held masks: zero XOR each, no new rendering/scoring. The helper is not a default material, export modification or replacement for the user's art references.

PHX Node22.22.1, Three0.179.1, esbuild0.28.2; source bundle generated by `node_modules/.bin/esbuild gbuffer-viewer.mjs --bundle --format=iife --outfile=gbuffer.bundle.js`. Same command independently rebuilt exact locked bundle SHA bb4498baf73ddb7080c2ddb7249728b76e96731063a48b379441dda074b3fcec; generated dependency bundle omitted from this source-only archive. Native source provided via configured local paths. Use a unique fresh directory for qualification/held output; `capture-gbuffers.py config-qual.json qualify-render`, `qualify-gbuffer.py`, and frozen `capture-gbuffers.py config-held.json held-render` then `compare.py`. `compare.py` refuses existing evaluation output. Read original lock/protocol prior to replay; source pixel/hash variation across another runtime must be explicitly reported rather than silently considered exact. Actual measured capture wall 22.38s qualification, 47.41s held, separately from detection timings. Actual independent owner qualification and held comparison are not a new research e, but continuation of existing Q10/e3.
