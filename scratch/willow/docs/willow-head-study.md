# Willow: connected cranium and layered hair — geometry checkpoint

This records verified R5 and R12 intermediate character studies, not a final aesthetic acceptance. The original user-supplied video establishes visible hairstyle, facial features and outfit. The supplied inferred bare-head sheet fills hidden crown/neck/reference angles; no factual bald view exists. Source media and generated reference images remain outside the repository. The role's measured cage and original geometry parameters are in `scratch/willow/profile`.

- `head-seat-vertices.json` and `head-seat-topology.json` are the measured closed seed; `scratch/willow/tools/willow/cage-eye-rings.py` reproducibly authors two actual 18-vertex open eye-boundary loops and a neck opening. R4 intentionally changes topology; the new explicit cage is editable independently of the seat. Subdivision/physical seating are shared `base/neutral-study` operators, retained from Manju, verified identical source hashes; no camera angle controls geometry.
- Two Catmull–Clark refinement levels form the cranium. Physical eye whites, colored iris and pupils are recessed inside the open eyelids; upper/lower ink is real ribbon geometry attached to the true boundary. Current UVs are stable indexed placeholders, not a completed paint atlas, and blink/mouth morphs have not been rigged.
- Hair uses the generic guide-pair volumetric loft for separate locks. A continuous inner scalp curtain behind the visible head supports outer asymmetric curled ribbons, fringe and cowlick. Hair in R5 is bound to Head; R12 introduces a physical free-length armature. Expressive features, material map refinements, cross-hair layer contacts and final aesthetic approval remain work.
- The neck ring blends Head and neck_01; all components are normal skin geometry on the same 113-joint skeleton as the body and wardrobe; wardrobe spring motion is unchanged. The detailed appearance uses the shared role-tinted illustration material and pen pass. A portable GLB has ordinary materials; the custom browser line treatment is not baked into the standard asset.

Run `npm run head:lab` for independent offline low-cage/neutral/hair views. `npm test` tests shared architecture, body/hand, poses and cloth. `npm run head:verify` exports and independently loads the exact asset with the standard GLTFLoader, checking the two authored eye loops, retained correspondence, normals and weights. The user-authorized original media is needed separately for manual comparison; this file does not include private paths or pixels.

Source identity (private pixels are not committed): original supplied video SHA256 fbf19ecae49be325b1b3d6259873cf6fc9f1f04730017aff52a3b0f799ed7a23; supplied inferred bare-head sheet SHA256 abd089e0097f9f61bbda4bbbd7840cf0dea6dc7636821ca6714c1b3af0412f56. Actual blue iris positions were measured on the inferred frontal sheet and recorded as numerical world-space role controls. R5 adds fixed-surface upper eyeliner, upper iris wash, lower iris pigment and side ear helix; the R4 eye-cage topology remains unchanged.

`npm run head:asset-preview` builds a second review page using the independently loaded exported GLB. It offers standard materials and optional shared illustration, bare head/hair/full character, and the actual imported pose/cloth clips. `scratch/willow/tools/willow/compare-inferred.py` takes an authorized external inferred image and actual bare renders at 0/30/60/90/180 degrees for a shared-scale, crown-translation-only silhouette comparison. It intentionally distinguishes generated inferred references from the observed source video.

## Verified R5 checkpoint

- 784 editable low cage vertices, 737 polygons; two 18-vertex physical aperture boundaries and one 32-vertex neck border. The independently loaded refined head has 12,039 vertices / 23,808 triangles.
- The exported ordinary GLB is 13,344,892 bytes, SHA-256 `f7806e266f648ddc37a5226fab729e8766bc5a5ca383d6e3ae176bf153cad708` for this exact run. An independent standard Three GLTFLoader loaded 194 skinned meshes and five clips; normalized weights/indices and normals validated (zero invalid normals). Forty-three real browser renders used the imported asset: 27 head/hair/full turntable views, four poses, four standard-material renders and eight sampled points from the imported cloth animation. No external requests or JS errors.
- Actual imported bare silhouette aligned to the **generated inferred** sheet with a single whole-view translation at crown and shared physical scale. IoU at 0/30/60/90/180 degrees: 0.9554 / 0.9470 / 0.9536 / 0.9655 / 0.9306. Symmetric mean contour distances 2.42 / 2.97 / 2.61 / 2.08 / 3.90 mm. 30 and 60 were not used for the initial silhouette fit. This evaluates silhouette, not exact facial feature identity or ground-truth original-video calibration.
- The role can be rebuilt locally; no source pixels, private inputs, rendered screenshots, generated GLB or cache are committed. The comparison tool expects numpy, Pillow and scipy for local private review. Body and clothing tests, hand/body/material factory fixtures and the three two-character shared topology fixtures passed.
- Visually unresolved: original film's larger-headed lively anime proportions, delicately swept hair and expression/ear relief are not fully matched. Hair attachment is skinned to Head but not yet a secondary-motion simulation. The existing real cloth movement is verified; this commit is a geometry-and-portability milestone rather than visual approval.

## Verified R12 physical hair and proportion checkpoint

- Primary film upright frames 4.5 and 7.0 s gave projected body-to-head ratios approximately 5.66 and 5.43. The role changes actual cranium and optic scale to 1.22, with pinned base of neck, rather than altering the camera. The generated bald sheet informs hidden geometry; neither the inferred sheet nor inconsistent AI-animation pose angles are claimed exact ground truth. The 784-vertex R4 low cage keeps its recorded topology and physical two eye apertures, uses a smaller eye width and lower brows, and reattaches optics to the actual subdivided surface.
- The 25 actual hair solids comprise 23 shared swept volumes, closed crown, and inner scalp curtain. Local return and orthogonal section constraints removed the R6 candidate's 2,192 individual-solid intersections; all 26 solids (head included) are independently loaded and checked in standing, t=.85, 1.20, 4.80 s: 0 true strict nonadjacent triangle intersections **in each individual primitive**. This is not a cross-layer or coplanar collision claim. The shared source `base/neutral-study/swept-ribbon.mjs` includes the independent validated finite-frame guards (`e822a842...`). Guarded and pre-guard actual R10 exports were byte-identical.
- Sixteen physical long/inner/cheek locks receive five actual ring-center bones per lock (80 additional nodes), upper root blending stays pinned to Head and the lower weights follow real ring positions. The same reusable Pilot spring solver governs pendulum travel, inertia, damping and a rear one-sided guide. Standard GLTFLoader measures peak tip travel relative to its anatomical head of 184.94475 mm in the exported turn, maximum upper-root movement <1e-8 mm, and 4.8 s settle ~0.0000031 mm. The true coat solver and body attachment tests remain unchanged.
- `npm run hair:verify` rebuilds a self-contained asset, imports the actual GLB, checks the armature motion, then compares six additional time points and t=1.20 s in the turn plus standing/greet/offer (10 total samples), actual world-space vertex arrays to the single shared exact noncoplanar triangle predicate. Final R12 sampled hair-to-apparel and visible anterior-face region crossings = **0 / 10 states**. R8 standing had 4,184 hair-to-apparel and 148 visible anterior-face pairs; R11 had zero apparel, 83 anterior-face; all raw counts retained. The 2177 remaining actual head/hair pairs in each R12 pose are all on the authored upper/root sections (not free lengths): 691 inner curtain t=.823–.958; other swept locks' t=.000–.173. Of these, 2173 satisfy the independent crown/back/temple centroid band; 4 near the scalp cutoff remain explicit diagnostic root-only pairs (three left, one right cheek lock, head y=1.65491172 or 1.65498106, close to the 1.655 m crown criterion). No raw pairs are silently discarded. The audit records exact triangle pairs, real ring-coordinate ranges, and region counts in `dist/hair-audit/root-audit.json`; it is not a blanket exception list or a proof of clearance. No `--allowlist` is used.
- R12 exact asset for this checked run: 15,615,524 bytes, SHA256 `551b9b40583220fad28ca9bfaa7a82f4b24d5995bc36084ed27105e29ba5486f`. Standard loader: 208 skinned meshes, 193 rig nodes, five clips, 12,039 head vertices and 23,808 head triangles, 0 invalid normals. `npm test` also checks actual exported secondary motion; run `npm run hair:verify` for the slower full exact pose/root report. These reports, references and rendered pixels are build outputs, not Git assets.
- Aesthetic gap remains: the source is a moving hand-drawn design with thinner delicately separated linework and more specific expression/hair layering. R12 materially improves head/body proportion, true curved taper and free-end movement; the rear curtain and curls still need visual refinements and inter-layer contact testing, mouth/blink morphs and final custom material rendering.

## Verified R15 source-guided coiffure and layer-contact checkpoint

- Primary close frames (3.0 / 8.2 / 10.5 / 11.0 s) show short temple/ear locks and a mainly shoulder-back long coiffure. Secondary supplied four-view design confirms those broad traits, but has different proportions and incomplete visible surfaces. R13 replaced R12's projecting long front locks with short curled temple leaves and narrower rooted rear sides. R14/R15 use thinner inner sweeps, staggered actual depth for neighboring outer sweeps, less transverse guide oscillation and separate inner fill, with 16 additional real tapered warm ink meshes carrying their host ribbon's longitudinal UV weights. Neither viewpoint nor outline pass steers neutral geometry.
- `scratch/willow/profile/hair-observed.json` records the secondary four-view design SHA, approximate visible outline samples and common-scale crown anchor. `scratch/willow/tools/willow/compare-hair-design.py <authorized-design-original> <actual hair-render directory> <output.jpg>` overlays the real imported hair silhouette at front/right-oblique/right-profile/back. One display scale from front crown-to-chin span is reused, with translation at each crown. Approximate view registration and source occlusion make it a diagnostic, not numerical ground truth: rear hair needs additional length/width, lateral crown shoulders still puff, and cowlick is taller than the generated design. Primary film comparison remains separate.
- A review-mode defect was isolated instead of pretending a geometry hole: the independent GLTFLoader `hair` visibility pattern had omitted five original inner-layer solids while full mode showed them. Direct actual projected triangles intersected the apparently empty rear-profile pixels; complete-assembly re-render has no such rear crown slit (R14 apparent 1,574 transparent pixels before viewer fix, R15 complete assembly 0 there). The viewer now asserts **all 25 actual named hair solids** are included. Small transparent side-front eye-window gaps still require visual assessment. Actual material/export loader also asserts 25 physical hair volumes, not a broad substring count.
- Exact R15 GLB SHA256 `889007fb1980386d7f498545afd9f550846c69fd0629a2772a96b6322246851f` (15,930,748 bytes). Actual 224 skinned meshes, 193 rig nodes, unchanged 12,039-vertex/23,808-triangle head, five clips, normalized weights/normals. `hair:verify` protocol: 10/10 actual static/motion samples zero visible anterior-face and zero hair-to-apparel strict pairs; 26 solids × 4 representative poses = 104 actual per-solid strict intersection checks, all zero. Actual upper root motion remains pinned <1e-8 mm, peak free tip travel relative to Head ~185.23 mm, 4.8s settle ~0.0000031 mm. Head/hair raw root intersections 2,107 in every sampled pose; 2,106 both the explicit physical scalp/attachment bands, exactly one remaining root-only near the crown criterion (head triangle 23050 and left cheek solid triangle 299, centroid y1.65491172, 1.655 cut). These are diagnostics, not a global allowlist; no pairs suppressed.
- New `npm run hair:layers` reproduces true 300-pair crossing counts among the 25 separate physical hair volumes (same strict predicate, actual standard-loader skinned triangle positions). All raw intersections retained and classified by real longitudinal root UV; `bothFreeOuterCandidate` is an outward angular-coordinate heuristic, **not an invisibility or appearance proof**. R12→R15 standing raw pairs 24,643→16,776, both-free 11,341→5,573 (-50.9%), both-free outer candidates 1,563→546 (-65.1%). At t=.85s during the turn raw 25,472→17,039, both-free 12,143→5,821 (-52.1%), outward candidate 1,599→527 (-67.0%). R15 standing 9,119 double-root and 2,084 single-root pairs; moving .85 double-root 9,126 and single-root 2,092. This establishes meaningful reduced interpenetration while preserving visual continuity, not layer collision freedom. The exact reports preserve pair identities and actual roles for continued guide edits.
- R15 has clearer short forelock and rear ink curves, restored layered continuity and real cloth/secondary hair motion. The actual moving source still has a longer, flowing back mass, thinner/warmer variable strokes, more expressive optics and manually drawn cloth detail. Continue those refinements with real silhouette/pose evidence.

## R20: continuous sculpted fringe, lower curtain, and actual exposed ear

The supplied original film is primary (recorded SHA-256; no media in Git). `scratch/willow/profile/hair-film-observed.json` separates four directly observed frames (0.10, 1.20, 5.95 and 7.00 s) from the inferred four-view design in `hair-observed.json`. Source and model are displayed under a **common approximate head-height registration**, not a fitted film camera; the turning rear observation is deliberately compared to a rest model only for qualitative review. The measured source side/oblique visible hair endpoint length is about 2.37–2.40 projected head heights; unseen/covered rear ends are not an observation. Front frame cowlick height is 26/103 head heights; near-profile 28/108. To reproduce the board from authorized private local paths: `python -B scratch/willow/tools/willow/compare-film-hair.py <video.mp4> <real-GLTFLoader-captures> <board.jpg> R20`. Use `compare-hair-design.py <inferred-sheet> <captures> <overlay.jpg> R20` separately. Both reject the wrong source hash.

- R15 → R20 actual unloaded-independent standing geometry: same crown 1.79858 m; cowlick above crown .11683 → .07630 m (-34.7%); upper hair half-width (all actual vertices in y1.63±.014m) .20069 → .16610m (-17.2%); lowest free end .99740 → .90523m. The lower curl guide extensions are tapered by layer with longer central back; the widened head-only orthographic review camera (.55 m half-span, center y1.381) now captures the entire actual assembly. These are measurable mesh changes, not claimed camera registration accuracy.
- R16/R17 first preserved all six independent front ribbons, but actual 35/60-degree renders revealed visually fragmented/scissor-shaped overlapping fringe ends. R18→R20 uses a **single physically closed continuous sculpted scalp fringe** with smooth angular crest channels and actual tapered 3D pen ribbons, plus a separately swept, perpendicular-section crescent cowlick. The superseded six front solids and role guide definitions were removed, not hidden by the viewer. R20 reshapes the short rear-ear guides and changes the inner curtain's true angular cut so that auricles can be seen. 19 actual physical volumes = 17 shared swept closed bodies, crown, inner curtain. All still included in actual independent asset review and strict contact census checks.
- Short ear roots, longer rear strands and actual garments remain bound to the existing anatomical and secondary skeleton. `npm test`, `npm run build` and independent `check-head-export.mjs` validate 213 actual skinned meshes, 193 rig nodes, 5 animations, unchanged 12,039 head vertices/23,808 triangles, 2 physical eye openings, zero invalid normals, max weight error 4.47e-8. Exact GLB of this run: **15,583,040 bytes** SHA256 **c6252bcdd117327530dd85392d77bdb0b1ae47d04fe75bd283c1f74491fe894c**. Deterministic re-export matched actual SHA. Peak hair free-tip travel relative to Head 200.277 mm, pinned-root travel <1e-9 mm and settle at 4.8s about .00000306 mm. Original cloth movement regression and fit probe values remain unchanged; real wind/settling checks still pass.
- Ten actual sampled pose states all have 0 exposed anterior cranium/hair strict crossing pairs and 0 hair-to-apparel strict pairs. At stand there are 2,237 raw hair↔head pairs (2,101 satisfy both explicit scalp and UV-root criteria; 136 short rear-ear leaf pairs fall outside the chosen first 27% root coordinate but within the independently defined scalp region; all retained, not waived). All sampled poses retain 2,237 or 2,236 raw head pairs. The 20 actual individual solids including head are audited in four poses; no exact strict self-crossings. This is not a general cross-part or coplanar collision proof.
- Standing inter-hair all 19 physical solids, 171 distinct pairs: raw14,097, both-free5,155, outer angular candidate415, both-root7,992, one-root950. Prior R15 25-volume raw16,776, both-free5,573, outer candidate546; **the census changed** with continuous fringe, so this is not controlled same-solid-count collision improvement. Current visual layers still intentionally overlap and must be refined. No exemptions applied.
- The actual primary film comparison shows an honest remaining major difference: longer visible side clumps hang around/in front of the shoulders in the film, while the current long model hair stays largely behind the shoulders. Next evaluate separate genuine forward drape guides with cloth contact and angular real-view checks, and refine expression/eye/line work using the independent role references. Back swish in the generated film is not a registered physical 360-degree scan, so cannot be claimed reproduced by the rest pose.

## R24: physically draped forward shoulder locks (next visual checkpoint)

The visible side clumps in original film frames 0.10/1.20 s now have two **additional actual closed swept solids**, distinct guide pairs and ten extra anatomical-parented secondary bones (five ring centers per new strand). The asymmetric guides follow the side of the head, then shoulder and the front/outer edge of the coat rather than merely enlarging the rear curtain. The two root zones are fixed to Head and only distal lengths deform. The parameter table is in the Willow role, not the common sweep/fitting code. No image plane or view-dependent geometry.

- R21 first physical forward path cleared all ten sampled clothing/face tests but visually floated. R22 closer drape exposed 22+164 strict mantle/sleeve pairs at .65s, 192 sleeve at .85s and 16 mantle at 1.60s. R23 moves only the identified distal left curl forward (not all roots or clothing) and broadens upper hair, eliminating those cloth hits, but had four forehead strict pairs at each sampled pose. R24 increases the forehead guide's physical normal clearance, not the diagnostic mask. All ten full sampled posed geometries now yield **zero exposed anterior-cranium/hair and zero hair/apparel strict pairs**. The actual shoulder drape is still not identical to source: the far-side front lock has a visible gap/less fullness in near-profile, and the near-side original short curled ear framing sometimes differs. Keep fitting/illustration work separate; do not call this final likeness.
- Actual exported GLB 16,070,568 bytes, SHA-256 `8f8fdc22fac4a493b5fc3a84086076ec15d9d3bab6527e294e0aed255eec9ec9`. Independent loader verifies 219 skinned meshes, 203 bones, five clips, same two physical eye holes/12,039 head verts/23,808 triangles, zero invalid normals. 21 physical hair bodies (19 closed sweeps, crown and inner curtain). All 22 head/hair solids × four actual representative poses checked independently by the same strict triangle predicate. New forward tips independently travel 36.358 and 31.926 mm in imported clip relative to Head and both settle by 4.8s to about .000003 mm; pinned roots <1e-9 mm. Real rear hair peak stays 200.277 mm, and garment regression remains unchanged. `hair-motion-check.ts` now explicitly requires non-rigid independent movement and settling for each new drape.
- All 210 actual distinct standing hair pair diagnostics total 14,551 (8,446 both-root, 950 single-root, 5,155 both-free, 415 outward angular candidates). Relative to R20 all +454 are both-root; both-free, single-root and outward candidates are exactly unchanged. No new free-region strand crossing in this sampled standing pose, **not** full cross-hair or motion collision freedom. Head↔hair raw count 2,473–2,474 across the sampled poses; standing 2,337 both-root/scalp, 136 scalp-outside-UV-root, one root-only borderline (same head triangle 23050 centroid y1.65491172 / new left drape tri166; scalp threshold1.655). Report all pairs, no exception removed.

## R26: asymmetric front shoulder hair (scoped visual checkpoint)

Original film frames 0.10 and 1.20 s show the near ear mostly exposed, with a short curl around its side and most hair falling behind that shoulder; the far shoulder has a broad, longer, forward curl. R25 first assigns two different fixed rest guides, using the actual lateral scalp surface for the short near-ear curl. Its far ribbon became an unnaturally thin projected streak at 60 degrees. R26 changes the actual orientation and width/depth of the far ribbon's rails and shortens the other curl. These are role-specific fixed 3D guide coordinates, not camera-angle corrections or new hidden reference pixels. The primary film comparison uses approximate crown/head scales and manually noted angles; the separately generated four-view/overlay is secondary, not ground-truth calibration. The far lock now has visible body in near-profile, but at rest it remains too broad on the front and separated from the chest; rear locks still have rigid-looking ends. This is a reversible scoped intermediate, not acceptance of likeness.

- Exact R26 ordinary GLB: **16,070,796 bytes**; SHA-256 `780001245e1ccff9a79e7f8498884892c66abb6d8519549e292ad7cab884a05e`; repeated export is byte-identical. 219 skinned meshes, 203 bones, same 12,039-vertex/23,808-triangle head and two physical eye apertures. All 22 physical head/hair bodies × 4 sampled actual poses pass individual strict self-crossings (88 checks). All 10 actual standard-loader samples have **0 exposed anterior-cranium/hair and 0 hair-to-apparel strict crossings**. Raw head/hair rates are 2,487–2,491; standing 2,371 simultaneous scalp/root, 116 scalp-outside-UV-root, 4 root-only, 0 outside both. No pair is removed or waived.
- All 210 distinct standing cross-hair pairs are measured: raw 15,320, both-root 8,753, one-root 1,087, free/free 5,480, outward angular free candidate 435. R24 was 14,551/8,446/950/5,155/415, so R26's hair-shape change increases actual cross-layer overlap, including 325 free/free and 20 outward candidates. This is a visible aesthetic tradeoff and explicit next constraint, not a clearance improvement or a claim that the extra contacts are all legitimate. Root/scalp and layered contact diagnostics do not prove arbitrary animation, stiffness or coplanar clearance.
- Real imported animation independently measures far and near curled front-tip travel of 32.320 and 18.310 mm relative to anatomical Head, respectively; both settle at t=4.8 s to about 0.000003 mm, while the rear peak remains 200.277 mm and roots are fixed. Existing clothed rig, fits and movement regressions remain unchanged. The standard imported cloth-turn clip was rendered at eight actual successive times with the cape lifting, trailing and settling; no view-based geometry changes.
- The rendering work is a separate exact-asset ablation (R24 unchanged inputs; six full/head views with alpha pixel-identical). Optional real depth edges and semantic grooves retain the old colour-only default, and the role's warm-dark pen uses role-specific shading rather than a Pilot colour map. The ordinary GLB is unchanged by preview material selection. The actual source top/model bottom is not a pose-matched 360-degree scanner reconstruction. Expression, hair volumes and individual layer clearances remain open.

## R28: near-ear curl consolidation and reduced forward lock thickness

R27 removes the redundant positive-side cheek solid instead of burying it beneath a second near-ear strip. The remaining short curl follows one authored physical path, with its own dynamic rings and clear ear visual. The far forward lock becomes narrower and closer to the torso by changing its actual rail distances/orientation and sweep thickness; not camera yaw or scaling. At world y=1.25 m, same standing 60-degree projection and +/-15 mm vertex band, its actual mesh width is 68.4 → 49.1 mm and foremost z=221.6 → 195.7 mm (R26 to R27/R28). At y=1.32 m, width=95.5 → 69.2 mm and foremost z=207.3 → 178.9 mm. These measures are only the projected actual standalone lock, not a registered source-fitting score. R28 moves three middle rows of the short guide by 2–5 mm locally near its actual contact with the inner curtain; no other garment/head/lock source changed from R27.

- Exact ordinary imported R28 GLB: **15,826,008 bytes** SHA256 `e6359050e71fd17434914447fdd0ea4938e9ba411924ce65ef634357e800963e`. Independently loaded 216 skinned meshes, 198 bones, same 12,039/23,808 cranium and two eye apertures, no invalid normals, same normalized weight tolerance. 20 true closed hair volumes (18 swept, crown and inner curtain), 17 physically moving locks, two independently skinned forward drapes. The exact census assertions reflect the deliberate removed duplicate; neither the geometry predicate nor region boundaries changed.
- All **21 head/hair solids × four actual pose states = 84** individual-solid crossing tests pass, and all ten whole-sample positions have zero exposed anterior-cranium/hair and zero hair/apparel exact strict pairs. Raw head/hair totals 2,252–2,254. Standing bins: 2,192 scalp-and-root, 56 scalp-only outside longitudinal root, 4 root-only near threshold, and zero neither; no allowlist. Standing all 190 distinct pair diagnostics: raw 14,161, both-root 8,270, single-root 766, both-free 5,125, outward angular free candidate 415. Relative R27 14,229/5,187/415, near-ear↔inner curtain both-free 183→121; relative R24 (old 210 pairs; 14,551/5,155/415), the total/free census is lower, but not a like-for-like solid-count proof. Raw remaining layers are not suppressed.
- Standard imported cloth-turn animation verifies both new actual tips move independently (far 32.767 mm, near 14.885 mm relative to Head) and settle at 4.8 s to approx .000003 mm. Peak rear travel remains 200.277 mm; roots bounded below numerical tolerance. Eight rendered times show cape inertia and return. The body, eye geometry and garment profile remain unchanged.
- The optional role palette and semantic pen grouping use the same independently QA-tested shared implementation recorded on main `34bc733`, with ordinary opaque mesh shading/depth requirements and no geometric edits. Primary film above model below uses the original observed images, same approximate head-scale diagnostic; rendered asset and source poses are visibly different. The front-hair fit is less broad and the ear is better exposed, but the source's naturally fuller rear curls, larger lively expression, finer hairline shape, and closer chest drape remain unresolved visual objectives. This is a measured runtime and shape milestone, not a final likeness approval.

## R34: coherent near-rear mass fitting (not a new sculpted curl)

A visibly observed outer rear contour in the original film at 0.10 s is stored as 25 manual numeric points with fixed approximate crown/head registration in `profile/hair-film-observed.json`. `scratch/willow/tools/willow/compare-observed-rear-outline.py` reproducibly measures the rightmost silhouette of the actual projected hair mesh triangles in standard-loader standing pose dumps. This is a diagnostic on one approximate observed near-profile with the same 60-degree model camera, not a calibrated camera reconstruction, fit to the opposite side or proof of the entire character. All candidates share the same 289 observed rows and the same 124-pixel normalized head scale.

- R29 sculpted one actual closed near-side C return but the adjacent rear strands still determined the outward silhouette; R30 moved these two separately inward, achieving 14.536px mean absolute horizontal contour difference instead of R28 21.827px but introduced 596 extra both-free and 83 outward-angular pair candidates. R30 is rejected, not hidden behind a visualization.
- R31 applied a consistent one-to-one radial/longitudinal rest map to the complete physical groom: R29's 58 intersecting part-pairs each retained all five counts (though 11 part-pairs had equal numbers of individual free triangle IDs exchanged). The radial move nevertheless pushed the return into the actual animated bishop sleeve: real t=.65/.85 yields 246/170 strict clothing crossings. Rejected. A continuous map does not prove pose clearance; actual garment depth matters.
- R32 corrects depth using a triangular monotone coordinate map (y first, then x, z unchanged); sampled garment/visible face clear. However R29's new C still contributes a few additional outward-angular pair candidates relative to R28. R33 is the clean single-variable control: preserve R28's entire original authored guide set and change only the coherent map; contour 18.118px, outer angular count unchanged 415, no new intersecting part-pair, 4 additional interior free pairs reported.
- R34 is the selected scoped exterior-fit milestone. It keeps R28's original guides, restricts the same fixed coordinate deformation to actual positive-side, negative-z rear mass (without shifting the near-ear front drape), and smooths its common weight blend. The root-independent `base/neutral-study/rest-coordinate-map.mjs` applies the same finite coordinate mapping to every physical hair surface and actual attached stroke before anatomical spring binding. Role-specific y/x functions are in the Willow profile; z depth stays unchanged and no camera or pose determines the neutral vertex positions. The same physically valid standard asset can be exported without the optional pen pass.
- Exact selected R34 ordinary GLB: **15,826,000 bytes** SHA256 `0fcbd2759f2726ae505e70f11f38cda92b527f9f87e662bb2f98468d8402aed6`; independent import verifies 216 skinned meshes, 198 bones, 20 actual hair volumes, the same 12,039-vertex/23,808-triangle face and two authored eye apertures, no invalid normals. All 21 head/hair solids × four real pose samples = 84 individual strict self-crossings checks pass. Ten actual whole-pose samples yield zero anterior-face/hair and zero hair/apparel strict crossings; raw head/hair totals 2,252–2,254 are retained.
- Standing all 190 distinct physical hair pair diagnostics: raw14,163, both-root8,271, one-root765, both-free5,127, outward angular free candidates415. Relative R28 14,161/8,270/766/5,125/415: no new intersecting component pair (58 remain), outward count exactly unchanged; +2 raw/free within established component pairs (inner layer3/4 +2, undercurtain/side long +2, side long/curtain6 −2), not claimed a total crossing reduction. Relative R33 it eliminates two free crossings and restores the unchanged near-front curl. No exceptions removed.
- Fixed one-view diagnostic mean absolute horizontal difference **21.827 → 18.090 pixels** (approximately 17.1% reduction); final 12 observed lower rows 26.167 → 18.083px. This is not IoU or exact 360-degree fit. Real two front tips move 32.767/14.885 mm independently relative to Head and settle at 4.8s around .000003 mm; rear peak remains 200.277 mm; garment/body/face source geometry untouched. Real nine camera angles and 8 turn/settle timestamps from the ordinary GLB were rendered. The observed source's larger free return curl, moving rear silhouette and expressive face remain distinct artistic objectives. Do not trade away layer and garment gates to simply improve this one-view contour.

### R35c — the physical neutral-to-joyful mouth

Observed primary film at 0.10 s (near-oblique, tiny neutral mouth), 7.00 s
(front, joyful open mouth), and 11.00 s (close joyful). The video is external
reference media, not repository content; the actual source/model visual boards
are private review evidence. The source camera is not reconstructed, and
these are expressions and approximate view matches rather than a calibrated
whole-face likeness score. The earlier small curve on a closed skin has been
replaced by a real third facial aperture, not a texture/plane toggle.

- `python scratch/willow/tools/willow/cage-mouth-expression.py` reconstructs the authored
  810-vertex / 755-face low cage from the preceding immutable anatomical
  cage. Two concentric mouth edge-flow bands terminate in an 18-point
  anatomical aperture. Neutral and Joy are explicit vertex arrays sharing
  the exact same connectivity; conventional two-level Catmull–Clark yields
  a 12,362-vertex, 24,384-triangle face with a 72-point mouth boundary.
  Ear, eye and portrait features still use R34 data. Hair instead samples
  the frozen preceding anatomical surface so its actual 3D pose is unchanged.
- `scratch/willow/model/expression.ts` attaches a continuous material-
  partitioned physical cavity: a thin dark lip rim, pink inner lining,
  and a narrow upper tooth band. The actual subdivided edge is the anchor.
  The neutral slit is deliberately nondegenerate; compared with neutral
  the actual headed/skinned lip width goes from 17.464 to 61.705 mm and
  height from 3.522 to 40.367 mm (the open aspect is 1.529). The earlier
  R35b open aspect was 2.005, visibly too flat relative to the reference.
- The role-specific head binder preserves each endpoint's vertex correspondence
  and applies physical head scale before recalculating its endpoint normals.
  The ordinary standard GLB includes the new named `Joy` morph on four
  primitives and the `Joyful smile` animation clip, independently composable
  with the previously exported body/cloth motion. The standalone browser
  study provides a smile slider using the same 3D target.
- `npm run expression:verify` freshly exports the ordinary asset, uses
  standard Three.GLTFLoader to seek the actual animation and evaluate
  nine true weights (0 to 1 in steps of 0.125), and checks the real vertices
  and indices. All ten within-/cross-primitive strict non-coplanar categories
  pass at every sampled weight; entire head at 0/0.5/1, mouth ROI against
  all head triangles at other weights. Both physical material seams measure
  zero separation in the tested posed coordinates. Minimum actual doubled
  triangle area 4.8198e-8 m². Full Joy combined with greet and actual moving
  cloth turns at 0.85 and 1.20s shows zero exact mouth-region vs 20 physical
  hair entities. These are sampled checks, not continuous-path proofs or
  clearance guarantees at arbitrary simultaneous poses.
- `python scratch/willow/tools/willow/compare-expression-baseline.py R34.glb dist/willow-wardrobe.glb`
  verifies every previously shared primitive. All 214 other common meshes'
  actual POSITION/NORMAL/TEXCOORD/index/JOINTS/WEIGHTS bytes and all five
  previous animation sampler values are unchanged. Only the face's intentional
  topology revision and old mouth stroke replacement differ; eyes, actual
  hair, garment geometry, rig and body animations are retained.

The final standard GLB (SHA-256 daccd86d3da647764f84a26d53485a924d73211da6fadc311bc42cfdd60af65f, 16,199,908 bytes) was rebuilt byte-identically. The complete prior neutral hair gate still passes: ten actual visible-face/apparel contact samples zero, unchanged 2,252–2,254 raw existing scalp-region contacts, all 84 head/hair physical-solid posed self checks zero. The actual standalone browser slider changed 760 RGBA pixels for neutral→Joy in the tested front view (zero page errors or network calls).

The physical mouth is not yet a complete facial-expression system. The
source's more vertical eye openings and iris, natural eyelid closure and
softer lower face are subsequent independent geometry iterations.

### R36b — fixed source-driven vertical eyes, with physically coherent ink

The same original 11.00 s 644×804 frame provides a visible frontal eye
observation, rather than using the generated blue-haired reference as the
character's measurements. The manually traced left opening has an approximate
64×60-pixel visible extent (aspect 1.067) and iris boundary 40×57 (0.702).
After an approximate common inter-iris scale, R35c's actual rendered color-
support hull is 106×77 (1.377), iris 59×70 (0.843); R36b's 90×85 (1.059),
iris 64×82 (0.780). The source outline is a manual visible edge trace,
render outlines are raster color-support hulls; this is not pixel-exact
camera calibration, and R36b's absolute opening is still somewhat smaller
relative to eye separation than the source. Private comparison boards show
front, 35, 60 and 90 degrees of the actual same portable model and original
video above rendered neutral/Joy views below.

- `python scratch/willow/tools/willow/sculpt-eye-aperture.py` derives 108 physically
  editable role-specific low-cage XYZ offsets on the two existing true eye
  rims, adjacent support bands and outside bands. Apply the same deltas
  to both existing mouth endpoint cages (no camera input, no new index graph).
  Decrease aperture width around its anatomical center by 14%, increase
  height 12%, move lower supporting rows appropriately, and use the original
  seat's signed depth offsets. The depth calculation is from actual source
  numeric cage surfaces, not a second head generator. The earlier anatomical
  hair-binding surface remains frozen.
- The matching existing 3D sclera/iris primitives now occupy the taller
  opening. The two actual iris meshes carry explicitly opted-in ordinary
  glTF `COLOR_0` vertical pigment (not the generic packed glove color);
  there is no view-dependent renderer or hard two-block iris overlay.
  A narrow dark pupil and pink lower highlight follow the shape. The upper
  ink is one continuous actual eyelid ribbon, replacing separate overlapping
  outer lashes and the old bifurcated eyeliner; brow and tiny nose pigment
  are softened. The upper lid crease remains a narrow physical surface stroke.
- Standard GLB R36b SHA-256 06178c28f9c6eb10a11f34a9130e79af176805b4c6a649108378dba50cf88233,
  15,966,216 bytes, 208 skinned mesh nodes, 198 skeleton bones, six prior
  clips. The decoded real skin topology still has the identical 12,362 points,
  24,384 triangles, index digest 141c58db83e19cbcd4281748badd5b8012f4e012d3cc30a418d30afbf9535ab4,
  UV/JOINTS/WEIGHTS/morph slots unchanged; local fold/near-zero-area count
  zero. Maximum actual shape edit 5.571 mm. The actual prior rigid eye
  surfaces had 28 head/optic and 154 inter-optic strict crossing pairs.
  R36 initially removed inter-optic but left 32 head-vs-separate-lash contact
  pairs; the consolidated R36b has zero optical internal, head/optic, and
  optic/optic crossings for both Joy endpoint appearances using the shared
  exact gate. `npm run optics:verify` freshly exports and verifies all 18
  optical primitives, pure Head attachment, actual portable pigment ranges,
  neutral full head and Joy anterior eye-domain head checks. This is
  specifically the fixed no-blink asset and sampled strict gate.
- `python scratch/willow/tools/willow/compare-eye-baseline.py R35c.glb dist/willow-wardrobe.glb`
  compares all actual exported attributes, indices, morph deltas, and
  previous clip sampler accessors. 188 original common mesh nodes unchanged,
  20 changed solely eye/nose/cranium, ten obsolete eye overlays removed,
  no new body/hair/wardrobe/physical mouth mesh. All three separate physical
  mouth parts' base/target values and all six original animation clips are
  exactly unchanged.

The forthcoming blink is a separate physical sculpt/morph test; the source's
closed 1.20 s expression and remaining softly rounded cheek, ear and hair
shapes are not claimed to be solved by this open-eye candidate.

### R37e — actual fixed 3D eyelid closure, independently composable with Joy

The primary 1.20 s film frame shows closed eyelids with raised mouth ends;
the 7.00 s and 0.10 s original frames provide the open-smile and neutral
counterexamples. The private upper-reference / lower-render board uses
one ordinary GLB and three actual animation states, at approximate matching
views. This is not a reconstructed source camera. The small open mouth of
the actual closed-eyes example still differs from the source's closed-lip
smile; the rounded cheek, ear and hair art remain unfinished.

- `scratch/willow/tools/willow/sculpt-blink-cage.py` produces 72 authored low-cage eye
  boundary/support XYZ offsets in `scratch/willow/profile/blink-sculpt-deltas.json`.
  A fixed physical head target closes the two existing 72-point apertures;
  the dark actual eyelid ribbon and upper crease follow the moved skin.
  Brows are anchored to the corresponding physical target surface. The
  six fixed optical meshes per eye (white, dark rim, iris, pupil, blush,
  light) keep their previously sculpted geometry: no camera input, hidden
  alternate head, transparent eye toggle or separate 2D eye sprite.
- Earlier intermediate candidates exposed real moving eyebrow/skin and
  folded terminal-rim intersections. The final nondegenerate closed skin
  aperture remains 0.767 mm median / 0.928 mm maximum tall, from a 40.519 mm
  initial median opening. The connected physical dark waterline contracts
  the remaining optical opening to 0.0321 mm median / 0.0523 mm maximum,
  while the physical skin indices retain their original correspondence.
  The skin aperture remains 48.239 mm wide; the optical aperture is not
  claimed to be a perfectly welded zero-area shape. At the actual 900-pixel
  portrait views (0/35/60/90 degrees), the visible blue color-support pixel
  count changes from 7,948/6,472/3,939/1,733 open to 0/0/2/1 closed; the
  last two are tiny antialiased residuals, not a visible open iris.
- The ordinary GLB has 208 skinned meshes / 198 bones / 182,224 vertices /
  325,760 triangles, 8 actual clips, and named `Blink` targets on seven
  primitives (the head, two physical eyelid inks, two folds, two eyebrows).
  Its previous `Joy` remains on four physical components. An independently
  evaluated ordinary Three.GLTFLoader seeks the `Natural blink` clip to
  0.44 s, verifies all seven weights are one, finds 28.147 mm maximum
  actual head displacement, and verifies all twelve rigid optical
  geometries stay in place. `Eyes closed smile` samples Blink=1 and
  Joy=0.045 at 1.50 s. `npm run blink:verify` uses that real export and
  checks nine ordinary Blink weights (0..1, step 0.125) plus .5 and 1
  combined with Joy=.045. All eleven sampled configurations have zero
  strict head-self, optical-self, head/optic or same-eye inter-optic
  penetration counts; the head is tested whole at endpoints, eye ROI
  versus all head triangles at intermediate weights. This is a scoped
  sampled test, not a proof over all combinations or continuous motion.
- `python scratch/willow/tools/willow/compare-blink-baseline.py R36b.glb dist/willow-wardrobe.glb`
  asserts every one of the 208 pre-existing base geometry, UV, index,
  skin and material-attribute arrays, the previous named morph deltas,
  and all six pre-existing animation sampler semantics are exactly
  unchanged. `npm test`, `npm run build`, ordinary head/expression/hair
  export audits and the previous 10 sampled neutral visible-face/apparel
  hair-contact gate also pass; the old other scalp-region contacts
  (2,252–2,254) are retained and are not presented as zero whole-model
  penetration. The original cloth/hair dynamic displacement and settling
  gate is preserved (rear tip peak 200.277 mm, fixed root, near-zero
  settle).
- The accepted actual GLB was exported/re-exported from this source,
  SHA-256 b45639e21de9bbcb4ce1f0a15d20cb0bdab8b722f4197fb7019d5ee1ab33ab9b,
  16,290,668 bytes. The private actual multi-angle/outcome boards and
  independent audit JSON are evidence outside the repository, not
  reference assets or generated build products committed to source.

### R38f — physically curved closed-lip smile on the same face

The primary observed 1.20 s frame shows an upward-curved closed-lip
stroke accompanying closed eyes, rather than the small opening of the
earlier combined eye-smile clip. The actual R38f asset adds an independent
named `ClosedSmile` target; the earlier `Joy` / `Blink` mouth and eye
states and all previous skeletal motion remain available.

The fixed role profile `scratch/willow/profile/closed-smile-profile.json`
defines one smooth mouth-local spatial deformation. Every existing mouth
skin/cavity/rim/tooth position is mapped through the same coordinates, so
shared material edges are exact. The x width increases 1.7×, the local
aperture height factor is .35, the raised corner curve is 3.9 mm before the
role head scaling, and the upper support transition ends below the
existing orbit. The 92% signed-depth following uses the loaded closed
anatomical seat's real projected surface, retaining the local depth of
each existing physical mouth component. It is sampled on the already
subdivided indexed geometry, not a painted lip or an independent mesh
reconstruction; `scratch/willow/tools/willow/sculpt-closed-smile.py` checks the same XY
parameter map on the editable 810-point / 755-quad low cage. The final
body/head/eye topology and previous base attributes remain untouched.
Earlier independently rebuilt lip rings produced up to 110 true head/rim
contacts; a shared XY-only map passed the mouth gate but introduced a
visible facial shading band and small visible blue residual in the
combined eye smile. Full-depth following subsequently exposed four
actual head-self pairs at the endpoint. The final small margin corrects
these in the actual GLB while preserving the cleaner appearance.

- `npm run closed-smile:verify` freshly exports and imports the actual
  standard GLB via ordinary Three.GLTFLoader: 208 skinned meshes, 198
  bones, 10 actual clips. Four physical mouth components share
  `ClosedSmile`, and the additional actual `Closed-lip smile` and
  `Closed-lip eye smile` clips retain the old eight. At 1.50 s the new
  combined clip activates all four physical mouth targets and all seven
  previous Blink targets together, with Joy zero. The standalone preview
  keeps Joy and ClosedSmile controls mutually exclusive; Blink remains
  independently composable.
- Nine ordinary smile weights and two combined Blink/ClosedSmile states
  pass all ten within/cross physical mouth-component strict tests (whole
  head at 0/.5/1, mouth ROI for intermediate samples). The head vs all
  eighteen optical surfaces also has zero strict crossings at these
  eleven actual samples. All 144 actual eye aperture boundary positions
  are byte-exact in the new smile endpoint. Both skin/cavity seams remain
  exactly coincident; minimum actual doubled triangle area
  2.55737e-8 m². Width 17.464 → 29.688 mm; projected corner height relative
  to the center 1.836 → 3.891 mm; median / maximum physical aperture
  2.892 → 1.012 mm / 1.151 mm at full smile. This is visibly a narrow
  curved closed-lip expression, not a claim of welded/zero-area lips.
- The actual exported final asset SHA-256 is
  1d04e99c6508077ecc2317ad14f55e6823a9e777d607a88a5f7b70036c4dafee
  (16,603,996 bytes), rebuilt byte-identically. All 208 prior geometry,
  normal, UV, index, skin and attribute arrays, previous named Joy and
  Blink targets, and the previous eight actual clip sampler semantics
  match R37e exactly, as checked by
  `python scratch/willow/tools/willow/compare-blink-baseline.py R37e.glb dist/willow-wardrobe.glb ClosedSmile`.
  Full npm test, build, previous real Joy nine-weight checks and three
  previous simultaneous Joy/moving-hair contacts pass. Only the
  newly authored closed-lip smile was added. The gate is sampled, not
  evidence of all possible simultaneous arbitrary morphs or a completely
  intersection-free whole character.

Private actual reference-versus-render and fixed multi-angle expression
boards show the smile under the same model/camera conditions. The original
reference is not a calibrated recovered camera. The fringe, hair tips,
cheek silhouette and ear art still visibly differ from the source and
remain independent subsequent geometry studies.

### R39c — observed asymmetric 3D fringe and scoped root silhouette

The original observed 11.00 s frontal frame shows a pronounced asymmetric
opening on the left forehead between curved fringe clumps. The old broad
evenly scalloped crown was not that silhouette. The actual hair/skin
boundary was manually traced at a coordinate grid on the source and on
both real rendered models. An approximate 2D similarity registers the
two eye centers (source (255,407.5)/(397,407.5) pixels, actual model
(342,521.5)/(563,521.5) pixels). On the same 189 visible boundary x
samples, mean absolute registered pixel distance drops 29.25 → 16.83;
the observed high opening is at registered y=307.5, old model 418.4,
new 313.9. `scratch/willow/tools/willow/measure-fringe-trace.py` reproduces the metric
from caller-supplied private traces. This is manually traced local
projection evidence, not a calibrated whole-face or 3D accuracy claim.
The 0.10 s and 1.20 s oblique original frames remain independent visual
checks. The source front cowlick curvature/direction, ears, cheek shape
and layered rear hair still differ; do not present this as finished.

- In `scratch/willow/profile/hair.ts`, the hairline now has explicit
  irregular angular tip depths. The introduced high notch and staggered
  longer tips are physically part of the same connected closed crown.
  Six actual tapered ink trajectories have independently authored
  start/end parameters and curvature on that same 3D surface. Reduce
  the cowlick width/depth and height, and the near auricle short curl's
  upper two guide widths and section depth. No billboard or camera-driven
  shape. The common swept-ribbon and fixed-rest mapping remain unchanged.
- Actual combined standard GLB SHA-256
  962d6e6dcef9a8207af0b7985c07485564179d90879edd221082b64e3e4fd9b6
  (16,603,976 bytes), rebuilt from the R38f face plus the independently
  tested hairstyle. `scratch/willow/tools/willow/compare-fringe-baseline.py` verifies
  196/208 actual prior mesh arrays exactly unchanged. Twelve intentional
  changed meshes: crown plus six real fringe inks, the cowlick solid
  and its ink, and near-side Front drape lock 1 solid and two inks.
  All ten previous clip names/channels and facial morph sampler values
  are exact; only four rotations for hairstrand9 in the Cloth turn
  animation differ. Actual standing/neutral, Joyful smile, and combined
  Closed-lip eye smile remain available in the one portable asset.
- The actual ten sampled skeletal poses have zero visible anterior
  hair/head and apparel strict crossings. All 84 per-solid posed
  self tests (21 actual head/hair solids × 4 poses) zero. Raw other
  head/scalp crossing count drops to 2,238–2,240; these are not
  exempted or called zero. The independent actual fixed-head-frame
  neutral, Joyful smile and complete Blink+ClosedSmile endpoints also
  have zero tested hair vs visible cranium, 18 physical eye components
  and three mouth components. `scratch/willow/tools/willow/check-fringe-expressions.py`
  performs this separately from the moving hair/cloth test.
- The same actual previous R38f asset and R39c asset were separately
  decoded/sampled with the same pose, exact shared triangle gate and
  classification. Between 20 physical hair solids (190 pairs), standing
  raw total 14,163 → 14,110, both-free 5,127 → 5,121, both-free outer
  candidate 415 → 415. Actual Cloth turn and rest at 0.85 s: raw
  15,399 → 15,344, both-free 6,338 → 6,347 (nine added strict pairs
  within the existing Inner scalp curtain / Front drape lock 1 pair),
  both-free outer candidate 601 → 601. A new Long side curl 1 /
  Front drape lock 1 pair has 16 strict encounters with both regions
  root-classified in each of the sampled states. No new free-region
  component pair. These overlaps are explicit unresolved contacts;
  nothing is globally exempt and the outer candidate is UV-based,
  not proof of visible occlusion. This scoped silhouette milestone
  retains the older result as a rollback point.
- The first repeated hair verification exposed that a sibling
  `layers-standing.json` was accidentally interpreted as a pose input.
  The actual standard GLTFLoader dump now invalidates the prior
  manifest before export, and writes a completed ordered pose manifest
  only after all true pose data are available. Each sample's exact
  bytes, name/time and actual whole-GLB SHA-256 are bound together.
  Formal contact/self checks require the actual GLB, and root/layer
  checks verify the same actual asset and pose digest; unrelated
  sibling summary JSON is not considered a pose. The focused
  `npm run check:hair-pose-manifest` fixtures reject wrong asset,
  changed bytes, incomplete/duplicate manifest or non-pose files;
  a real pre-existing sibling result was ignored in the new actual
  ten-pose run. For an explicit comparison asset, the same compiled
  `hair-contact-dump.mjs OUTPUT --dense --asset BASELINE.glb` provides
  its separate true-pose manifest. This is evidence provenance,
  not a new collision algorithm.

Private registered and real-render boards and exact raw reports are retained
outside the source repository; no original source image/video or built GLB
is included in this source checkpoint.

## R40c: physically taper exposed roots, not the crown or free body

The R39c actual object-ID turntable located elevated dorsal slabs on
Back curling curtain 0 and 6, and a thick upper side-lock attachment.
Two rejected coordinate-wide recess trials hid some silhouette spikes
but made the ends blunt and added root/scalp crossings. R40c instead
tapers the existing closed sweep's local radius within its pinned
attachment stations. A small continuous center recession applies in
the very same section frame. Both physical ink ribbons follow their
actual section; all other hairs, crown, closed end topology and the
free body remain fixed. The profile and source contain no camera rule.

Actual exported Willow GLB SHA-256
`372ee42e23652cbaceddfaf8f161360ae6ad42e869e3d67b6e23051f834b2acb`
(16,603,980 bytes, 208 meshes, ten clips). The ordinary GLTFLoader
five-angle review shows the upper contour improvement and finer attachment;
some thick overlapping visible layered hair remains. The physical root
position changes end at t=.142857 (rear pair) and .232143 (side).
`python -B scratch/willow/tools/willow/compare-root-baseline.py OLD.glb NEW.glb`
checks seven changed physical/ink primitives only, 201 untouched meshes,
all indices, UV, joint weights, previous morphs and all 1,027 animation
tracks exact. Actual standard-asset motion is unchanged.

The manifest-bound ten sampled real skeletal poses have zero tested
visible-face and apparel strict crossings and 84 physical solid
self checks zero. Standing raw head/scalp encounters 2,238→2,202;
the rear pair's old head contacts disappear. The existing 56
Front cheek lock -1 outside-root scalp encounters are unchanged.
The same 190 pair layer domain at standing gives raw
14,110→14,083 and at Cloth turn and rest .85s gives 15,344→15,319.
Both-free strict face IDs are identical, not merely their totals:
5,121/6,347 and outer candidates 415/601. There is one new
Inner layered lock 0 / Back curling curtain 0 component pair:
49 strict both-root encounters at each sampled state, explicitly
reported, not exempted. The net reduction is entirely pinned-root
contact; this is not a proof that all layers or continuous motion
are intersection-free. No reference images or built assets stored in Git.

## R41c: actual source-observed lower jaw and fixed chin-edge definition

The video has a narrower, rounded lower cheek and a readable chin/neck
boundary. On the primary frontal 11.0 s frame, manually measured dark
jaw edges in six visible rows (480–530 px, above the neck-contiguous
portion) are registered with the two eye centers. Two independent
ordinary GLTFLoader evaluations of the actual 1.5 s Joyful smile clip
under the same fixed camera give a mean absolute jaw width error of
51.746 → 26.746 registered pixels (48.3% reduction, same six rows).
This is an approximate frontal registration, not a calibrated 3D scan.
Side/oblique reference crops remain distinct actual poses.

The physical edit is 80 explicit low-cage x deltas, away from two graph
rings of the real mouth/eye openings and the neck attachment. It does
not edit the scalp guide used to bind hair. The corresponding subdivided
head changes 2,552 actual position vertices, at most 10.33 mm, x only;
its affected triangle normals retain orientation. All 344 actual
open-boundary vertices (neck, 144 eye and 72 mouth) and their three
POSITION morph deltas remain bit-exact, as do old topology, UV, weights
and all other 207 meshes. ClosedSmile is re-evaluated against the new
lower face, so not all interior head morph delta values are unchanged.
An actual independent comparison found 464 interior ClosedSmile delta
rows changed (max 3.27 mm), 92 Joy rows changed by Float32 rounding,
Blink POSITION fully exact. The old 1,027 animation track values remain
exact; five new tracks animate only the lower jaw ink with its host.

Separately a narrow foreground chin-edge ribbon is anchored by
triangle IDs and barycentric coordinates on the actual head surface,
not a flat overlay or yaw-dependent deformation. Each of its 226
vertices and 224 triangles has the corresponding three real facial
morph positions. After an overly long stroke / dark neck-tone trial,
the final stroke tapers before the ear and the neck pigment is reduced.
The 1,677 localized vertex-color values are ordinary portable skin
material data (untouched upper face is white multiplicative tint).
The ordinary asset review recognizes the new physical mark and
preserves that color in its optional drawing material. The separate
standard-only review imports only Three's GLTFLoader, renders
front/oblique/side/back plus real expression clips under two lights,
and confirms the ink and skin pigment exist outside the project
shader. The standard PBR shadows remain much more volumetric/dark
than the intended illustrated look.

The actual final GLB has 209 meshes, ten clips and 16,800,316 bytes,
SHA-256
`76d77f86d5e429245ec93ee2e6610547703ff23450a11b52218e9f93214d89b0`.
Run `python -B scratch/willow/tools/willow/compare-jaw-baseline.py OLD.glb NEW.glb`
for source scope. `npm run jaw:verify` re-exports the role, binds the
ten actual hair poses, and checks jaw head/self and all 43 other
anatomical/hair components in nine decoded morph states, then eight
ordinary-loader actually posed head/jaw states including the actual
five moving hair samples. All these tested strict gates are zero.
The old actual expression regression (9 Joy + three moving facial
cavity checks, 11 closed-smile states, 11 blink states and three
hair-vs-expression checks) passes, with zero true mouth seams.
The actual ten face/cloth sampled poses and 84 physical head/hair
self checks stay zero. Both actual inter-hair domains retain their
R40c totals (14,083 / 15,319) and exact both-free corresponding IDs
(5,121 / 6,347); previous localized overlaps are not reclassified
as permissible or claimed solved.

For the independent portable material view use
`node scratch/willow/tools/web/build-head-asset-preview.mjs dist/willow-wardrobe.glb
dist/willow-standard-review.html --standard-jaw`; it is not the
illustrated preview. Actual source/same-asset rendered boards, private
registered traces and 14 report digests bound to the verified asset
are retained outside the source tree. No original images or built
assets are committed. The art still needs fuller frontal/temple
fringe and smoother long layered hair, natural ears and eye taper.

## R42a: original-film pastel optical pigment and physical lid taper

The source anterior iris is much less saturated/dark than the previous
standard GLB iris. Connected visible blue and pink pigment components
in a manual left-eye ROI of the original 11.0 s frame versus the same
1.5 s Joyful smile evaluation of the actual R41c and R42a GLBs give
blue median RGB source 164/189/202, R41c 121/148/173, R42a
148/167/182; the upper blue bin improves from 81/112/146 to
135/151/167 versus source 143/159/173. The visible pink accent
increases from 26×15 to 34×20 px toward the observed source
24×18 px (~37×28 px with the approximate eye-spacing registration).
Its median becomes the observed 245/201/223. These are measured
appearance masks, not calibrated scene illumination or exact full iris
edge geometry.

The role profile changes actual blue and limbus disc radii, lower tint
disc radius/height, pigment, pupil material, and the existing physical
lid rim's tapered upper thickness. The pupil geometry remains exact.
The open/closed eyelid continues to follow the same actual skin rim,
and retains actual closed aperture and waterline metrics (median
0.767 mm / 0.032 mm). Whole lower face/cage/mouth/jaw/hair and cloth
are unchanged. The ordinary standard GLB stores the material pigments;
there is no angle-specific iris size or baked-view replacement.
The source upper lash sweep, oblique eye size and rim silhouette still
differ: this is a scoped improvement, not a finished eye reconstruction.

R42a actual GLB SHA-256
`9f686b1b17bb9166014bf8daf373935fc348be46a59646ff595739a8755348b6`.
`python -B scratch/willow/tools/willow/compare-iris-style-baseline.py OLD.glb NEW.glb`
confirms 199 of 209 mesh attributes and material definitions exactly
unchanged; only two iris blue, two limbus, two lower accent, two
physical eyelid ink (including their Blink targets) and two pupil
materials change. All indices, weights, UV, head geometry, facial/jaw
morphs and old 1,032 animation channel values remain exact.
Actual 18 optical parts in neutral and Joy have zero strict crossings,
all 11 actual blink/joy states zero, and all three tested face/eye/mouth
versus hair expression configurations zero. No old raw hair-layer
contacts are claimed to disappear. Actual source/old/new crop renders
and numeric measurements remain private outside Git.

### R43b — observed connected fringe and fixed optical style

This is scoped crown/fringe geometry, not a final hairstyle or reconstructed
camera. R42a eye optics are retained exactly. The 11.0 s original-film
numeric trace in `scratch/willow/profile/fringe-observed.json` drives 30
regularized angular controls on the same closed crown. Both inner and outer
surfaces receive the shallow crest furrows; the scalp shell stays connected
at the entire lower boundary. Eight curved tapered physical ink strips and
four small physical highlight strips sit above the sculpted host in the fixed
Head frame. No angle-dependent adjustment, source film or reference image
is part of the asset.

On the same 900×900 ordinary GLTFLoader front Joyful smile at 1.5 s, the
manually observed source trace registered by horizontal eye centers over
191 common columns has mean absolute upper-skin-boundary error 19.4857 →
4.4043 px. The high notch worsens locally (sampled target y309.4, previous
320, current 328), and the cap still looks heavier than the film at some
oblique angles. The registration is approximate, not a solved source-camera
pose; remaining angular eye-shape comparisons must first calibrate the view.
The diagnostic `scratch/willow/tools/web/fringe-id-viewer.ts` uses actual imported geometry
and returns the asset digest, color-to-name map and PNG capture; combine
with the PNG SHA-256 and invoke `scratch/willow/tools/willow/measure-crown-boundary.py`
for a numeric repeat. Reference media and diagnostics remain private.

Actual standard asset SHA-256
`bf9915110218a95c84f2f615a1b9482d35f9307cec008790e5d8e6c904f95283`.
`python -B scratch/willow/tools/willow/compare-crown-baseline.py OLD.glb NEW.glb`
preserves 202 of 209 prior meshes' decoded position/normal/UV/skin/morph
attributes, materials and named inverse-bind data exactly. Crown topology,
UV and skin remain identical; six existing crown strokes change and six
strips are new. All 1,032 old clip channels are identical. Each of the twelve
crown detail strips has zero strict self-intersections and zero strict
crossings with the crown host.

Ten posed face/cloth checks, 84 physical self checks, and the three
expression-state visible face/eye/mouth vs. 20 physical hair checks are zero.
At standing and actual Cloth turn and rest 0.85 s all prior physical
inter-lock both-free triangle pair IDs (5,121 and 6,347 respectively) and
outer-candidate counts (415 and 601) remain exact. No inter-lock entity pair
is added, but raw strict intersections increase 14,083→14,110 and
15,319→15,348, respectively, within existing crown-related pairs. This
does not establish that all hair volumes are collision-free. Existing 56
scalp-outside-root contacts remain. The long sweep, hair motion, cape,
other head/face construction, and body all retain the preceding geometry.

On this exact combined asset the previously accepted 11 blink / 11
closed-smile / 9 joyful-mouth / 3 coupled moving-mouth, and 9 morph / 8
posed jaw gates are also re-executed successfully, including the physical
hair/eye/mouth joint poses. The asset and actual pose manifests plus 15
report hashes are bound in the private R43b final receipt.

### R44b — a separate calm-gaze physical expression, not a new default eye

Reviewing the real original film across 25 sampled instants shows materially
different eyes: neutral or relaxed at 0.1, 4.5, 5.5 s; tilted soft smile at
9.0 s; wide-open joyful expression at 7 and 11 s. A single fixed eye
aperture cannot be inferred from those different expressions. A 60-degree
comparison had also been misleading: the same R43b asset's independently
fit approximate orthographic cameras for 0.1, 5.5 and 9.0 s have yaw
approximately 18, -4.4 and -10.7 degrees. These are pose registrations of
a hand-drawn source, not true camera extrinsics. The 9.0 s close view has
much larger anchor residuals (13.12 px fit, 11.16 px held-out); do not
reshape the base head on that estimate.

Keep all 215 old meshes' base attributes/materials and old morph delta
values, named joints/inverse binds and node transforms exactly. The ten
old animation clips retain semantic weights/tracks (new glTF morph-vector
columns are zero). Add one named physically deforming CalmGaze endpoint to
the skin and eighteen optical parts, using a local map on an intermediate
physical lid state: less high, slightly narrower and a flatter upper arc.
All maps use fixed rest coordinates, not viewing angles. The actual
standard GLTFLoader has two new clips, Calm gaze and Calm closed-lip smile.
The preview offers Calm gaze independently; it can combine with ClosedSmile
but not simultaneously with the previously separate Blink or Joy morph.
The previous fully open and Joy images remain exactly the same; actual
front and 35-degree Joyful smile renders were PNG-byte-identical to R43b.

Use the numeric source-only observations in
`scratch/willow/profile/calm-view-observations.json`.
`scratch/willow/tools/willow/fit-calm-views.py` accepts the frozen previous GLB, observation
profile and output JSON, with source images deliberately external. Fit
anchors are distinct from held-out ear labels and source jaw silhouette
rows. Do not refit the camera for comparison candidates. Use
`scratch/willow/tools/web/head-asset-viewer.ts`'s actual `captureRegistered` mode for
normal/illustrated/ID render under the same fitted camera. The raw asset
digest and exact image receipts permit `scratch/willow/tools/willow/measure-calm-views.py`
to verify the actual visible fill and independent jaw measurements.

R44b actual GLB SHA-256
`19aa81c7fd5c57d7daa5cb96468e6781fec500f68c6b8cc7a76ba6c2fbd302ec`.
Visible eye width/height mean absolute error (approximate source boxes,
in normalized 644×804 source-frame pixels) compared to the previous
actual partial-blink pose:
0.1s 1.778→1.118; 5.5s 1.250→1.450; 9.0s 6.981→7.235.
A fourth held-out 4.5s source view, outside shape-parameter selection,
2.074→1.421. Prior fully open poses are retained, not replaced.
A small camera sensitivity at 0.1s (yaw 15.6,17.2,18.3) shows improvement
0.625–0.660 px on each; at 5.5s (-8,-4.4,0) shows a small regression
0.033–0.300 px on each. The central actual visible upper fill edge fits
a line more closely in the candidates, consistent with the relaxed lid
style, but sizing is not universally better. Held-out lower jaw contours
are unchanged under this expression; the remaining face and hair
mismatch is not hidden.

All eleven sampled CalmGaze/ClosedSmile eye states have zero strict
head-region self, head-vs-optics and optical pair/self crossings. At full
calm the two actual eye apertures change median opening 40.52→26.25 mm
and width 48.24→43.41 mm (not a collapsing slit). The 72 original mouth
and 128 neck boundary vertices have zero CalmGaze delta, their positions
remain exact compared to the same ClosedSmile-only weight in three
tested combinations; the actual mouth partitions/jaw line/head crossing
checks are zero. Seven old/new expression configurations are verified
against the actual 20 physical hair volumes with zero specified visible
face/eye/mouth strict crossings. These do not pronounce the entire hair
layering free of contact. See `npm run calm:verify` and
`scratch/willow/tools/willow/compare-calm-baseline.py` for actual regression.

### R45b — diagnose and physically reveal the observed left ear

The real film shows a near-side exposed ear where the previous full standard
GLB hides it. Use the existing approximate source registrations, rather
than forcing a 60-degree reference angle or varying mesh geometry with the
camera. The numeric source-only `scratch/willow/profile/ear-view-observations.json`
records the source instants and the same held-fit cameras; 4.5 s is an
independent view, 9.0 s has the previously documented weak camera fit.
An actual ordinary GLTFLoader RGB entity-ID capture with hair hidden only
for diagnosis identifies Front drape lock -1 as the occluding volume.
`scratch/willow/tools/web/ear-occlusion-viewer.ts` emits those actual IDs and asset hash.
`scratch/willow/tools/willow/measure-ear-coverage.py` binds both old/new actual assets,
matched registration metadata and exact PNG hashes before counting.
In the **full** actual ordinary asset left-ear visible pixels change
0→4548/5070 (5.5 s), 0→5747/6447 (held-out 4.5 s), and 0→7723/9145
(weak-fit 9.0 s), versus a diagnostic no-hair pixel count. At 0.1 s
they change 2314→2336/2336. All four registered right-ear visible
pixel counts remain exact. These are diagnostic actual 3D visibility
counts, not an inferred source-ear size or a final likeness score.

The relocated upper drape preserves the existing longitudinal sections,
indices, UV and skin. Its sampled station map contracts each section
slightly and moves it laterally then rearward around the original ear.
The same operation affects the two existing attached ink strips. The
free lower rest tail (station t≥.43) remains exact. Four corresponding
secondary hair-bone rotation tracks are recalculated, preserving the other
old channels; the actual moving free tail differs by at most 11.05 mm
across ten sampled poses. It remains distinct from the stationary ear.
An earlier R45a attempt exposed the ear but failed physical visible-face
clearance and introduced new scalp crossings; it is not the chosen asset.

Actual R45b standard GLB SHA-256
`9ceab96b58852c3559e44080a06639c37f0578b58c879e6f34fb89253ee7736f`.
`scratch/willow/tools/willow/compare-ear-tuck-baseline.py` verifies 212 of 215 meshes
retain every geometry attribute, material and used skin; the other three
change only POSITION/NORMAL. Existing facial morph attributes, head/ear
surfaces, cloth, and unrelated animation channels remain exact. It binds
the R44b actual old mesh/animation state to the R43b old physical
hair-pose receipt where those evaluated poses are identical; the other
30 sampled hair/body geometry arrays remain identical in all ten poses.

`npm run ear:verify` re-exports the real asset, runs the existing ten
dense actual hair-motion face/apparel gates, then binds a separate
ordinary-loader ear/drape dump to those same poses and GLB. At each pose,
all 9 combinations of the 3 ear parts against the drape and its 2 inks
have zero strict crossings; all 3 responsible physical self checks
are zero. The existing 84 head/hair self checks and all sampled
visible-face/apparel checks remain zero; seven old/new expressions
against twenty actual hair bodies also remain zero. The same-domain
full physical layer totals at standing and Cloth turn and rest .85 s
improve 14,110→14,050 and 15,348→15,288. Only the existing crown/drape
partner count changes, 248→188. Both-free exact IDs 5,121/6,347 and outer
candidate IDs/counts 415/601 remain exact; the previous unrelated 56
scalp-outside-root contacts still remain. These are sampled physical
checks, not a global continuous collision-free assurance or a promise
of perfect overlap removal.

Source-above/actual-below comparison, ordinary material portraits (0,
-35, 90 degrees) and same actual cloth .85 s frame comparisons are
retained privately with image hashes. The left ear is now clearly visible;
the upper lock still bends outward more sharply than the hand-drawn
source, its lower end retains a previously visible gap near the body,
and the ear ink remains too pale. Neither the ear shape nor the overall
art is claimed complete. No original frame, render, or GLB is in Git.

### R46b — compact forward-facing physical auricle and inner ear art

The ear reveal exposed a previously smooth drooping side plate. The source
shows a readable curved inner rim and shorter visually separated ear contour.
Preserve all other character parameters and the physical old hair/cloth
assembly. Reuse the common `earField` and `surfaceStroke` implementations.
The role profile specifies the physical ear shape, yaw (39 degrees forwards),
fixed local chart (52 degrees oblique anterior/lateral), pigmented cubic
strokes and sample height. The ear host is an actual carved solid, not a
decal or view-dependent billboard. Sampling the actual triangulated parent
from a fixed anatomical chart places two tapered C-shaped 3D ink surfaces
on each auricle without the previous near-invisible side-facing projection.
A missing parent surface sample is rejected, not replaced by a default
offset. The original host-head and host-scalp attachment overlap remains
explicitly counted, rather than treating the ear as part of a welded head.

Actual R46b ordinary GLB SHA-256
`d930176e28ffb34fb78e628639938a0ff1d427bd4bb19ab6347f75052de478c4`.
Both true carved auricles have all edges of incidence 2 (2754 and 2796),
oppositely oriented along each shared edge, with nondegenerate real
triangles. The old ear self crossing counts 2 and 6 become zero; two old
nonmanifold edges of incidence 4 on each ear are absent. The previous inner
helix/cup crossing counts 16 per ear become zero; each actual ink strip
also has zero strict self and parent crossings. Both body auricles and
all four physically attached ink pieces are pure Head-bound, with the
same old inverse bind matrices; the rest of the asset is unchanged.
All 209 other meshes preserve geometry/UV/material/skin/morph attributes
and used inverse bind matrices; every existing node transform and all
1,074 old animation track values are exact.

Use `npm run ear:art-verify -- OLD.glb PRIOR_HAIR_POSES` after the prior
accepted asset has its actual dense hair-pose receipt. The matched old/new
ordinary GLTFLoader test `scratch/willow/tools/web/ear-art-motion.ts` checks all 31 large actual old
head, physical hair and apparel arrays (rest/indices and evaluated
world-space positions) before reusing them in each of ten articulated
poses, then separately captures each new physical ear part. It also
captures five actual face expression endpoints (neutral, Joy, Blink,
ClosedSmile and CalmGaze+ClosedSmile). Run `scratch/willow/tools/willow/check-ear-art.py`
with the two exact ordinary old/new assets, previous old full hair-pose
directory, two ear-art pose directories, and output JSON. At every
sampled articulated pose the combined ear-self count 8→0, ear-part
pair count 32→0; the ear-root vs head raw count 458→342; the scalp-only
hair contacts 269→228, with no new partner names; apparel stays zero.
The five expression states likewise give new left/right auricle-to-head
root counts 182/160 with zero ink/head crossing. The previous actual
10-pose visible face/cloth and hair-layer evidence remains applicable to
the identical loaded head/body/hair geometry, not to a supposed globally
welded/collision-free character. Two raw scalp/ear-root regions retain
real overlap and the right helix has six existing scalp triangle pairs.

The source/actual three-time comparison and ordinary PBR views show more
readable compact ears and visible curved ink, but the approximate manually
read source-visible bounding boxes at 5.5 and independent 4.5 seconds
have small regressions in the four edge mean absolute errors
(1.70→1.77, 1.43→2.07, 2.75→3.15, 1.46→2.14 source px).
Manual boxes on the low-resolution source are uncertain by roughly 1–2 px;
the same old fixed approximate camera is used, not refitted per candidate.
The physical old ear height was about 63.35 mm and the candidate is about
53.54 mm. The source visible ear lengths would sometimes favor the older
shape even though the candidate's readable graphic form is better.
An attempted height correction R46c reached 60.23 mm, but introduced
four open-boundary edges in the right ear and increased right ink/scalp
strict contacts 7→9. Reject it, rather than trade sound geometry for a
small image-box gain. This R46b is a scoped structural/art candidate,
not a complete face/ear silhouette match. Actual private comparison
imagery, hashes and raw pose evidence remain outside Git.

### R46b authoring representation migration

The accepted physical asset is now an explicit same-schema
[editable Willow head](../AUTHORING.md). Its genuine low cage,
refined skin, optical and ear/mouth parts, and four existing facial
endpoints are the formal role data rather than being regenerated by the
historical full-face builder during normal assembly. The old and new
ordinary GLBs are byte-identical at
`d930176e28ffb34fb78e628639938a0ff1d427bd4bb19ab6347f75052de478c4`;
the actual raw authoring attributes, fifteen pose payloads and eighteen
standard-material rendered pairs verify the representation-only migration.
This is independent from the next art fitting operation.
