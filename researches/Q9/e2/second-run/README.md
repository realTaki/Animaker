# Q9/e2, second run — Corrective bend shapes on Willow's elbow and Pilot's knee

**Status:** completed on one elbow and one knee. The claim **holds** on both, with one gap: it does not fill the hollow behind the knee.

**Two runs.** Another run of this question, on an elbow of Pilot's clothes, is recorded in the [main entry](../README.md). This one was made independently and its result is kept beside it.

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
- **No new self crossings.** At every angle arm 3 had as many as arm 1 or fewer. But a tight bend still folds the inside of the sleeve and the back of the knee through itself; the correction does not cure that.
- **The hollow of the knee stays.** A few centimetres off the joint line the trousers still pinch: the thinnest of nine cuts keeps 65%, up from 53%. The knee's weights run aslant (high in front, low behind), and turning each point by its own share cannot fill what that slant leaves out. The picture shows the notch.
- **The helper bones Pilot already has** fill that hollow, but swell the joint to 142% and add 54 crossings at 90°. Neither is right alone.
- **It stays local.** More than two limb radii away nothing moves at the elbow, and at most 1.7 mm at the knee. The largest shift at the joint itself is 16 mm (elbow) and 22 mm (knee) at 90°.
- **Blending two targets works.** Halfway between 45° and 90°, half of each target gave 102 and 103% of the depth.
- **Clothes.** The knee pads already crossed the trousers 1,071 times at rest, as they are sunk into them; bending changed that by less than 4% in arms 1 and 3 alike. The sleeve already crosses the cuff, tucks and mantle at rest (510), and doubles that when bent, slightly less with the correction. So pads and trims must get the same correction as the cloth under them, as they did here for the knee.

**Practical rule.** Use `bendCorrection` at elbows and knees and drive one target per 45°. Do not add loops for this purpose where rows are already 1 to 2 cm apart. Where the hollow behind the knee shows, add a small extra push there, by hand or with a helper bone much weaker than Pilot's.

**Limits.** One elbow and one knee from the same workflow, both under clothes: Willow has no arm inside her sleeve. Angles are about one fixed hinge; twisting and collision are not tested. Pilot's arms 1 to 4 replace its two helper bones by an even share of thigh and shin. "Depth" is the widest measure of a cut, so read it together with the thinnest cut.

## Run

```bash
npm run willow:export && npm run pilot:export     # Pilot needs Node 24 to match its accepted file
python researches/Q9/e2/second-run/run.py         # about two minutes on a CPU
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
