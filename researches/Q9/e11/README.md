# Q9/e11 — Continuous anatomical body junctions: observation feasibility

**Both frozen input-qualification attempts stopped. Neither body topology was tested on the real source.** The prospective connected-body hypothesis remains unevaluated. This is practical evidence about obtaining reliable body sections from silhouettes around open, branching anatomical surfaces, not a rejection of anatomically connected skin.

## Actual qualified source and study question

The exact external [Hinzka PerfectSyncSample / PS_Female VRoid](https://github.com/hinzka/52blendshapes-for-VRoid-face/blob/756f5abab7d2295ad5b5dbc2cd86972c388c48d2/VRoid_V110_Female_v1.1.3.vrm) at SHA256 36d6d242999d580bd0d3bcd8656bb2d4d5d4839f187d8198226bda905e1d9114 was already privately acquired for independent Q4/e3 oral research. No new download. The actual native Body skin primitive contains 3295 raw referenced vertices / 3030 position-welded vertices / 5970 triangles, connected Euler −3, with five expected boundary cycles: neck42, wrist13+13, ankle14+14 (96 edges total). This is a suitable whole torso/limb shape fixture, without hands, feet, head, or clothes. Actual native source skin exists but no native animation clip in this file; the intended pose test uses real user-owned Pilot R212 Run/Guard key rotations, anatomical rest-relative transfer applied to the existing source's actual native skin. Both original candidates would use the same analytic spatial weights, not source weights or meshes. The planned arms, 5970T budget, data and gates are in protocol.md. The prospective solver/GLB/held code is included for transparency, but none was run on the source after the two support stops.

The pinned author [usage terms](https://github.com/hinzka/52blendshapes-for-VRoid-face/blob/756f5abab7d2295ad5b5dbc2cd86972c388c48d2/README.md) permit private research subject to third-party rights. Embedded redistribution prohibited and [pixiv guidelines](https://vroid.com/en/studio/guidelines) reserve preset mesh rights. The user's HINOKA wireframe references are illustrative anatomical flow guidance only; no peer image, source mesh, texture, proprietary raw coordinates, native weight table, donor normal/depth/mask arrays, or original/source-dependent candidate has been copied to this public-safe packet.

## Two actual qualifications (same guards)

| Branch | Original 6 training views | V2 axis-aware + 4 additional training views |
|---|---:|---:|
| Trunk | 60 / 72 | 67 / 72 |
| Left arm | 9 / 56 | 56 / 56 |
| Right arm | 9 / 56 | 56 / 56 |
| Left leg | 72 / 72 | 72 / 72 |
| Right leg | 72 / 72 | 72 / 72 |
| **Total observed support** | **222 / 328** | **323 / 328** |

The original qualification requires at most 10% missing rays per branch and each station at least 6/8 radial supports. Stage 1 failed trunk and both arms. Exact post-stop native triangle ray witness in the original training views shows near-aligned arm side-view rays pass through the open wrist/arm cavity: zero front or back facet hits at the projected center. Last neck endpoint missed all six views (actual oblique source cut). In V2 the four additional training directions and pose-independent axis-aware filtering recovered all arm station rays; the predeclared observed-neck endpoint search selected 44mm proximal offset after 45 trials and recovered neck support. Yet torso station6 remains **3/8**, so the unchanged gate correctly stops again even with 98.48% global support. Three failed directions leave the side-view mask at only 1mm, while two lateral directions do not exit any of the six combined foreground masks through 250mm. The shared torso+arm silhouette does not identify a separate torso boundary. A future distinct observation method could segment branches/mark the shoulder junction; no additional repair assessed here.

V2 acquired exactly four new masks, reused six frozen and the same mapped native key rotations; 86 station-support queries, 688 radial rays (including neck search), 1,036,128 projection points. Measured new-mask render 0.01438s, original support stage0.22795s, V2 support 0.52258s track only these commands, not total research authoring. Neither actual A/B mesh was constructed; no native GLB or held deformation comparison and no artistic acceptance.

## Replay evidence, no source asset bundled

The initial locked protocol and scripts are exact: protocol.md, code.sha256, qualification-stage1.sha256. Approved amendment observation-amendment.md and amendment.sha256 link the original negative and record exact additional fixed train views and observation eligibility. Both exact actual training manifests store only hash provenance, both support arrays are booleans and scalar counts, not source masks. The original diagnostic and current diagnostic were computed read-only after each stop. The included one current figure derives solely from measured support booleans; no donor screenshot. The stage1 provenance manifest records its original standalone diagnostic JPEG digest; that redundant first-stage figure stays external/private, so the current source-safe manifest intentionally covers the selected composite only.

Run in a private separate scratch directory with authorized exact VRM and Pilot R212 GLB, existing Python NumPy/SciPy/Pillow, C++ compiler. Set REPO to the current canonical checkout (the external Q2/e6 decoder must match the SHA in config). Set VRM and MOTION to the exact private files; there is no automatic download. Start from this source package's copied code and create a *new* private replay output directory, not the included source-safe receipt directory. The V2 script checks the exact historical Stage1 train+retarget hashes, so different-platform drift fails closed instead of silently substituting inputs.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$REPO/researches/Q2/e6"
    mkdir "$WORK"
    g++ -O2 -std=c++11 -shared -fPIC code/raster.cpp -o "$WORK/raster.so"
    nice -n 15 python code/observe.py --source "$VRM" --motion "$MOTION" --private "$WORK" --raster "$WORK/raster.so"
    nice -n 15 python code/fit.py --train "$WORK/train" --fit "$WORK/fit"
    nice -n 15 python code/diagnose_support.py --source "$VRM" --motion "$MOTION" --train "$WORK/train" --fit "$WORK/fit" --out "$WORK/diagnosis"
    nice -n 15 python code/observe_v2.py --source "$VRM" --motion "$MOTION" --private "$WORK" --raster "$WORK/raster.so"
    nice -n 15 python code/fit_v2.py --train "$WORK/train-v2" --fit "$WORK/fit-v2"
    nice -n 15 python code/diagnose_support_v2.py --train "$WORK/train-v2" --fit "$WORK/fit-v2" --out "$WORK/diagnosis-v2.json"

The original and amendment stop conditions are intentionally preserved. The held solver and export code were locked prospectively but not run on real source. No future version or source mesh redistribution is implied.

## Independent actual qualification audit

The [source-safe peer receipt](independent-qa.json) verifies the exact original two observation stages, all supported/unsupported station rows, held isolation and actual diagnostic source ray witnesses. Both attempts stop before A/B generation; no topology or motion conclusion follows. The original handoff manifest preserves the frozen pre-archive reader and all original scientific source bytes; this current reader adds only the independent review note.
