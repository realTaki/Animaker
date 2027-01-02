# Q3/e62 • Is a numeric point table enough for a cluster of hair locks?

**Yes for partial repair; explicit overlap-depth evidence helped overall, but did not clear the per-view gate.** This trial repairs six distinct, intersecting lower back-hair components of the same original, artist-authored Akane (CC0) used in e60/e61, not detached copies of one strand. The geometry and occlusion are real; the bad starting positions and noisy numeric observations are simulated.

| Method | Four-view visible-lock macro IoU ↑ | Visible lock union IoU ↑ | 3D RMS (mm) ↓ | New crossing face pairs vs native ↓ |
|---|---:|---:|---:|---:|
| Known perturbed start | .3792 | .4817 | 10.24 | 974 |
| A. Per-lock numeric table | .5970 | .6720 | 5.64 | 691 |
| B. Same table + 13 relative-depth observations | .6428 | .7151 | 4.65 | 589 |

Both use the same 1,816 triangles, 12 numeric controls, 36 horizontal measurements at three stations per lock in two orthographic training views, fixed root and one linear solve. The initial deflections are in the fitter’s representational family. B receives 13 additional noisy calibration values (across two cameras, not 13 distinct lock pairs): a signed *metric depth difference* between two barycentrically corresponding surfaces at a shared isolated-projection pixel. This is privileged information, including layers the fixed host can obscure, not a depth an author can recover by reading one RGB frame. Improvement cannot be attributed to joint solving alone. Original points, face arrays, depth samples and perturbed meshes are not distributed.

A→B improved three held views: −145°/−12° .4891→.5598, 72°/+8° .5491→.5994, 177°/−18° .5322→.6000. At 145°/+12° it dipped .8174→.8121, crossing the pre-set −.005 bound. Most locks have few/no visible pixels in that view. We keep the failure, not a post-outcome exemption. Per-owner IoU uses visible native **or** candidate area; when both are empty that owner is undefined and excluded. Rates are per-view macro averaged over the defined owners, then averaged across the four views. See [saved counts and per-view scores](result.json).

Native already has 2,480 proper triangle-pair crossings in the measured domain. New identities, not total count, are the registered criterion: 170→158 between edited locks; 521→431 against the ten fixed Hair_back components. Gross crossing counts, including native crossings that remain, actually increase 2,545→2,558. Test omits tangencies, coplanar and swept contacts, other objects' physical contacts and collisions internal to individual components. Other head/side-hair surfaces are present for visibility. Thin tips and oblique views show variation; a better mean does not certify production geometry.

[Four held views](held.png): each color is a native lock identity, grey is fixed geometry. These are diagnostic renders, not beauty renders. [Protocol](protocol.md) locked locally at `113dfec3`, code at `1d97de72` before any results. Byte-identical archive equivalents are `aa38f673` and `827aadcb` (archived after execution; no claim of public preregistration). Seed 62; CPU only. One character in rest pose, no animation, no blind RGB reconstruction or replication of the creator’s 59-lock, 29-edit workflow. Next discriminator: same evidence budget (e.g. extra observable oblique-view landmarks in A vs measured depth in B) and independent characters.

Source: [Akane PC 1.1, 山野重工赤山派閥独立支部](https://booth.pm/ja/items/8861598), exact SHA-256 recorded in result.json. Practitioner motivation: [@hoshigomi’s numeric-back-hair report](https://x.com/hoshigomi/status/2137760976070189167); reported clump/edit counts are the author’s, not inputs or verification here.

Reproduce from the checkout, NumPy/SciPy/Pillow already present: `python researches/Q3/e62/run.py /path/to/original.fbx /path/to/new/results`. Verify saved evidence: `python researches/Q3/e62/check.py`. No asset download or installation by these scripts.
