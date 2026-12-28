# Q9/e2, second run — Corrective bend shapes on Willow's elbow and Pilot's knee

**Status:** completed on one elbow and one knee. The claim **holds as registered** on both: the joint keeps its depth and the total of self crossings does not rise. Two limits: it does not fill the hollow behind the knee, and it swaps some old crossings for new ones, so a dressed joint still needs its contacts cleaned (see below).

**Two runs.** The [main entry](../README.md) rejects a corrective shape on Pilot's elbow. It tests another tool (a shape copied from Blender's volume-preserving skinning), so the two results stand side by side. The section after the results compares them.

**Claim to test.** [`bendCorrection`](../../../../base/rig/bend-correction.mjs) keeps a bent elbow or knee from thinning. So far this is measured only on a test tube (71% to 100% of joint depth at 90°).

**Inputs.** Willow's elbow and Pilot's knee from this repository (`npm run willow:export`, `npm run pilot:export`), with their own skin weights and clothes.

**Arms.** (1) plain skinning; (2) plain skinning with two more edge loops at the joint; (3) `bendCorrection`; (4) loops and correction together. Same mesh, weights, pose and camera otherwise.

**Measures.** At 0°, 45°, 90°, 120° and 135°: joint depth and cross-section area relative to rest, strict self crossings, largest movement away from the joint, and cloth clearance. Export to GLB as a morph target and measure the reloaded file.

**Fails if**, on either joint, arm 3 keeps less than 90% of the depth at 90°, adds self crossings over arm 1, or is no better than arm 2. If two extra loops do the same job, the skill should recommend those.

## Result

![Elbow and knee bent by every arm](comparison.png)

Depth and area are percent of rest, measured on the reloaded GLB.

| Joint | Arm | Depth 45° | **Depth 90°** | Depth 120° | Depth 135° | Area 90° | Thinnest of nine cuts, 90° | Self crossings 90° / 135° |
|---|---|---|---|---|---|---|---|---|
| Willow's elbow (sleeve) | 1 plain | 93 | **72** | 52 | 40 | 72 | 72 | 573 / 760 |
| | 2 two more loops | 93 | **72** | 52 | 40 | 72 | 72 | 691 / 940 |
| | 3 `bendCorrection` | 100 | **98** | 96 | 95 | 98 | 98 | 503 / 682 |
| | 4 both | 100 | **98** | 96 | 95 | 98 | 98 | 599 / 806 |
| Pilot's knee | 1 plain | 93 | **71** | 51 | 40 | 71 | 53 | 0 / 158 |
| | 2 two more loops | 93 | **71** | 51 | 40 | 71 | 53 | 0 / 160 |
| | 3 `bendCorrection` | 100 | **99** | 98 | 98 | 99 | 65 | 0 / 126 |
| | 4 both | 100 | **99** | 98 | 98 | 99 | 65 | 1 / 126 |
| | 5 the model's own helper bones | 114 | **142** | 139 | 138 | 150 | 101 | 54 / 290 |

- **It keeps the depth.** 98% at the elbow and 99% at the knee at a right angle, against 72% and 71% without it, close to the test tube.
- **Two more loops do nothing.** They change no depth, because new points take the average of their neighbours' weights and so land on the same bent surface. Both limbs already had rows every 1 to 2 cm.
- **No more self crossings in total.** At every angle arm 3 had as many as arm 1 or fewer. These are not all the same pairs, see below. And a tight bend still folds the inside of the sleeve and the back of the knee through itself; the correction does not cure that.
- **The hollow of the knee stays.** A few centimetres off the joint line the trousers still pinch: the thinnest of nine cuts keeps 65%, up from 53%. The knee's weights run aslant (high in front, low behind), and turning each point by its own share cannot fill what that slant leaves out. The picture shows the notch.
- **The helper bones Pilot already has** fill that hollow, but swell the joint to 142% and add 54 crossings at 90°. Neither is right alone.
- **It stays local.** More than two limb radii away nothing moves at the elbow, and at most 1.7 mm at the knee. The largest shift at the joint itself is 16 mm (elbow) and 22 mm (knee) at 90°.
- **Blending two targets works.** Halfway between 45° and 90°, half of each target gave 102 and 103% of the depth.
- **Clothes.** The knee pads already crossed the trousers 1,071 times at rest, as they are sunk into them; bending changed that by less than 4% in arms 1 and 3 alike. The sleeve already crosses the cuff, tucks and mantle at rest (510), and doubles that when bent, slightly less with the correction. So pads and trims must get the same correction as the cloth under them, as they did here for the knee.

## Next to the first run

| | First run | This run |
|---|---|---|
| Correction | one shape at 112°, taken from Blender's Preserve Volume, driven by the angle | `bendCorrection`, one shape per 45° |
| Joint | Pilot's left elbow, arm and coat sleeve | Willow's sleeve; Pilot's trousers at the knee |
| Motion | five of the model's own clips, 41° to 109°, with its full skeleton | one joint about one fixed hinge |
| Volume or depth | enclosed volume error 84% smaller | depth at 90° 98 and 99% against 72 and 71% |
| Contact rule | **no pair of triangles may cross that did not cross before** | the **total** of self crossings may not rise |
| Other guards | shift under 50 mm, turned faces, look | extra loops as a rival |

Both corrections bring the volume back. The verdicts differ mainly by the contact rule. [compare.py](compare.py) puts `bendCorrection` on Pilot's elbow and lists the pairs ([compare.json](compare.json)); it was written after both results were known:

| `bendCorrection` | Depth 90° | Crossing pairs at 90°, plain to corrected | of these new | Pairs at 112° | of these new | Largest shift 112° |
|---|---|---|---|---|---|---|
| Pilot's arm with itself | 71 to 98% | 369 to 368 | 16 | 396 to 389 | 17 | 23 mm |
| Pilot's sleeve with itself | 71 to 100% | 2,952 to 2,769 | 281 | 3,262 to **3,362** | 557 | 58 mm |
| arm against sleeve | | 531 to 396 | 237 | 766 to 626 | 315 | |
| Willow's sleeve with itself | 72 to 98% | 416 to 389 | 123 | 577 to 558 | 131 | 40 mm |
| Pilot's trousers and pads | 72 to 98% | 5,601 to 5,627 | 62 | 5,693 to 5,642 | 100 | 57 mm |

- **By the first run's rule `bendCorrection` would fail too**, on every joint and already at 45°.
- **On Pilot's sleeve at 112° even the total rises.** This joint was not registered here, but it shows that the "holds" above should not be stretched to loose sleeves in a tight bend.
- The counts here cover everything within 22 cm of the joint, pads and tucks included, so they differ from the first table.

**Practical rule.** Use `bendCorrection` at elbows and knees for the volume and drive one target per 45°. Then check the clothes over the joint and clear new contacts; the correction does not do that. Do not add loops for this purpose where rows are already 1 to 2 cm apart. Where the hollow behind the knee shows, add a small extra push there, by hand or with a helper bone much weaker than Pilot's.

**Limits.** One elbow and one knee from the same workflow, both under clothes: Willow has no arm inside her sleeve. Angles are about one fixed hinge; twisting and collision are not tested. Pilot's arms 1 to 4 replace its two helper bones by an even share of thigh and shin. "Depth" is the widest measure of a cut, so read it together with the thinnest cut.

## Run

```bash
npm run willow:export && npm run pilot:export     # Pilot needs Node 24 to match its accepted file
python researches/Q9/e2/second-run/run.py         # about two minutes on a CPU
python researches/Q9/e2/second-run/compare.py     # under two minutes
```

Inputs (SHA-256 starts): Willow `7782b5e7c4d2c4e8`, Pilot `5877e769d1076a95`. All numbers: [result.json](result.json). A second full run gave the same file.

## Details fixed before the first run

What the two files hold, and what follows from it:

- **Willow's elbow is a sleeve.** The model has no arm inside `Bishop sleeve l`, so the sleeve itself is the limb. "Cloth clearance" can only be checked against her other clothes (mantle, cuff, sleeve tucks).
- **Pilot's knee already has a cure.** Its trousers carry two helper bones, one that turns half as far as the shin and one that pushes the hollow of the knee out ([knees.ts](../../../../tasks/pilot/motion/knees.ts)). Plain skinning in arms 1 to 4 gives the share of these helpers half to the thigh and half to the shin. The original helpers are added as a **reference arm (5)**, because they are what a modeler here would otherwise use. Clothes on the knee are its pads.

Definitions:

- Both joints bend from the pose the mesh is bound in, about the hinge at right angles to both bones. Child share `w` is the summed weight of the lower bone and everything below it.
- **Loops.** Every triangle is cut by two planes across the limb, a quarter of the limb radius above and below the joint. New points take the mixed weights of the edge they cut, which is what a loop cut does in modeling programs.
- **Depth.** The outline where the joint plane cuts the resting limb (trousers or sleeve only, without pads) is followed as the same material points into the bend. Depth is its greatest width seen along the hinge. The same number is taken on nine such cuts within one limb radius of the joint, and the thinnest is reported too.
- **Area.** Of the hull of that cut, seen across its own widest direction and the hinge.
- **Crossings.** Strict triangle crossings within three limb radii of the joint, on the same piece, and between it and its other clothes.
- **Away from the joint** means more than two limb radii.
- "No better than arm 2" means arm 3's depth at 90° does not exceed arm 2's.
- One target per angle is exported (45°, 90°, 120°, 135°). As an extra, 67.5° is measured with the 45° and 90° targets at one half each, as a driver would blend them.
