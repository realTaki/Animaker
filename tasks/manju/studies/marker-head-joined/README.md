# Manju role checkpoint — fixed-marker continuous head and neck

**Result: a closer external shape, still an artistic rejection.** This is an actual case using the existing Q1/e5 marker-camera estimate, Q7/e4 continuous head and Q2/e15 joined-neck method, not an additional Q/e or a promotion of the current role. See the narrated [executed notebook](experiment.ipynb) for source, actual geometry wire overlays, comparable renders, per-view results and independent verification.

The original user-provided Gemini bare-head film is unchanged. One bounded candidate uses 21 trusted marker-camera training frames and a single train-only alignment, then 13 shape-only held frames. The cameras are estimates from the same historically viewed clip, not ground-truth camera poses. The prior joined baseline saw the whole film; it is a historical quality reference, not a matched blind training ablation. New shape parameters see only the 21 training masks. The independent legacy diagnostic uses the prior eight approximate-yaw cameras and exact existing registration/ROI, with no additional per-view adjustment. Rear frames lacking marker support are shown as historical camera priors and do not enter the qualified held scores.

The method keeps the full radial face shape and an independently estimated neck, joins the ordered ring, and settles one bounded collar. Original protocol limits one head solve to 20 iterations and one settle to 12 evaluations. The actual controls comprise a 64 × 45 radial grid, 9 final neck parameters and 2 rounding parameters, not a low semantic quad cage. The evaluated standard GLB gives 5,114 welded vertices / 10,224 triangles (5,329 raw vertices), a closed oriented connected shell, zero strict noncoplanar crossings, no degenerate and no bad directed/shared/boundary edges. Actual readable CPU fit/export/physical report time was 8.81 s on one thread. This is a static carrier only: no ears, actual eye or mouth openings, pigment, hair, rig, motion or final contour details.

| Symmetric contour error (px) | Native C1 | Prior all-film joined | New fixed-marker joined |
|---|---:|---:|---:|
| Historical fixed eight | 3.263 | 2.296 | 2.001 |
| Marker train, ear omitted | 3.093 | 1.221 | 0.867 |
| Marker shape-only held, ear omitted | 3.180 | 1.357 | 1.334 |
| Marker shape-only held, all observable to chin | 3.477 | 1.757 | 1.555 |

The old joined vs new held ear-excluded difference is very small. New compared with previous joined has better all-observable contour, but no evidence that silhouette identifies interior anime face anatomy. All three actual masks use the same respective evaluation camera/ROI. In the common anterior chin/throat band, p95 true facet turn angle is 24.858° (C1), 9.431° (old joined), and 12.030° (new). The new maximum is 39.871° vs old 59.104°, but C1 has a different surface density and max 38.667°. This is not a uniformly improved smoothness metric.

**Independent QA and visual decision.** The physically closed carrier passes the stated scoped contour/geometry checks; actual art is rejected. The source/actual boards clearly show embossed brow–muzzle shape and pinched then widened neck, rather than the source smooth cheek and throat. The independent QA also found 84 global edge turns over 40° (72 artificial bottom-closure rim, 6 brow/nose and 6 posterior midline); 40 physical cap triangles have stored normals whose average dot with facet normal is negative. The cap is physically correctly oriented, but its stored normals are unsuitable if exposed. These facts qualify mechanical closure, not artist acceptance. Hidden neck below collar is unobserved, no true 3D face depth or camera available. The actual GLB has positive signed volume in exported frame (0.394794 H³); the original fitter's internal y-down geometric report uses a different orientation and magnitude, so its internal volume is not the export check.

The [original protocol](protocol.md), [frozen result](fit-result.json), [actual evaluation](actual-evaluation.json), [physical check](actual-physical.json), [source-throat support](actual-throat-support.json) and [independent QA](independent-qa.json) are preserved byte-for-byte. [Original outcome](outcome.md) was written before QA finished; the present README and notebook include its subsequent verified limitations. Two original actual boards remain exact. The model and role default, prior native C0/C1 and R3, and all Q2/e15/e16/e17 frozen outputs are unchanged.

Practical rule: a positionally qualified, shared reference frame and explicit head-to-neck join can measurably improve silhouette. Inspect independent facet normals, the actual multi-angle neutral clay, and local neck/face shapes as separate gates before adding openings, optical sheets or hair. Correspondence and a closed solid do not make a beautiful head.

## Replay without duplicating historical sources

The original four drivers are archived; the exact 16 historical helper files are already available in reachable merged Git commit bc788d5c90b3716518ab97450f881aae9d00f459. [Pinned source manifest](pinned-sources.json) records each Git blob and byte hash and the existing prior renderer helper hashes. The small camera-track.npz contains only the actual frozen 237 frame ids, estimated yaws and trust flags from the independent prior review; no raw geometry or texture. It is needed to replay the registration without retracking or changing the original camera. The canonical input video, original C1 and prior joined GLBs, prior B modular asset required by the historical renderer's preflight, and the earlier frozen legacy source crops remain external and are SHA-verified. The raw GLB outputs and raw mesh/control/mask arrays are not duplicated here.

Check the exact replay inputs (no fit, no render):
    python replay.py --repo /path/to/animake --source-study /path/to/legacy-source-study --c1 /path/to/C1-cc1.glb --joined-old /path/to/actual-manju-joined.glb --historical-b /path/to/B-modular-bare.glb

An explicit future replay can add --run --out /path/to/new-empty-dir using the existing Python scientific environment. It materializes pinned helper source from Git, adapts only the recorded machine locators in fresh driver copies, checks the original actual preflight/GLB SHA and verifies exact held results. Runtime and local JPEG font/render implementations may differ. The archived experiment has not been rerun during this handoff; the input-only check was executed successfully.

## Independent local follow-ups on the same archived carrier

Both tests start from the exact original marker head. They are distinct, uncombined physical candidates on the same historically exposed film and the same 21-train/13-shape-only-held camera roster. Neither improves art sufficiently for promotion. The appended sections of the [one executed reader](experiment.ipynb) show the actual matching primary comparison boards and stored-result readbacks.

| Scoped role test | Actual gain | Frozen reject |
|---|---|---|
| [Face depth fairing](face-fairing/outcome.md) | Medial p95 26.363°→24.992° and tiny held contour gain 1.334→1.330 px, protected source feature attachment and geometry unchanged outside support | 3/5; medial gain below threshold, maximum boundary turn increase +11.006°, still embossed closed face |
| [Collar-aware neck](neck-continuity/README.md) | Mechanical flare ratio 1.484→1.080, exact head rows and strict physical topology | 5/7; qualified held neck edge MAE 6.375→6.826 px, p95 physical turn 8.306°→14.640°, visibly creates ring crease and preserves upper pinch |

The [combined independent read-only QA](independent-dual-qa.json) and [original QA source](independent-dual-qa.py) verify all 39 held arm–camera masks, all three raw actual native geometries, preserved index/UV/metadata, and both local gates. Across all three actual carriers, the total global physical turns above 40° remains 84. The neck variant corrects the 40 negative mean cap stored normals to zero; the face variant retains those 40. This useful local normal correction does not resolve the neck transition or art. The original QA runner references the retained external source/candidate files; materialize exact compatible inputs with the historical pins for read-only reproduction, rather than copying those geometry arrays.

The continuous face needs a better shared transverse tangent/adjacent-band layout and genuine eye/mouth structures; fit the jaw/nape-to-neck transition jointly with the tube instead of treating the prior pinch as a fixed artistic boundary. These are practical next-method hypotheses, not validated repairs. Preserve the original head geometry and source cameras until a separately accepted candidate exists.

The original source-manifest and baseline reader identities at commit `9705db0c563539ff6a0a61bef2bd74c777cdde88` remain immutable; the current reader is an append-only presentation with exact baseline code/output cells retained. [Reader lineage](reader-lineage.json) and [current source manifest](current-source.sha256) distinguish the original and current reader versions. No separate role reader or production model has been added.
