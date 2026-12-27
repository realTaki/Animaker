# Shorter actual posterior lining return (R85)

A single narrow pink ribbon, `rose central fine return` (#66), was the main
source of a conspicuous isolated long strip protruding behind the existing
back silhouette, although the real body/clothing clearance was already
safe. This candidate keeps all other hair, skin, garments, material
pigments, ink, and expression assets fixed. It does not lengthen the dark
outer curtain or claim to solve the overall source hair silhouette.

## Authoring and failure evidence

A naive +0.105 H anterior translation of the free tail was rejected: the
true selected 677 crossings grew to 943 (430 added, 164 removed), with two
self-crossings and interactions with two additional adjacent lining surfaces.
Safe garment depth alone was not evidence of safe hair layering.

The accepted local method starts from the existing actual fixed rings.
Old crossing triangles were confined to sections 0–15. Freeze rings 0–17
and the root cap; solve a shorter distal centreline 18–28 with smaller actual
section envelopes. The single isolated constrained candidate used 3,100
real local obstacle triangles, a conservative isotropic section radius plus
0.005 H margin, a connected ordered candidate path, and closest-triangle
measurements. Transport the existing authoring section by the shortest
rotation between its old and new local spine tangent. This is a local
fixed 3D geometry edit, not a camera-facing deformation. The sampled
obstacle-envelope screen is not a collision certificate: the actual
complete physical triangle gate below is required after the solve.

`rear-return-distal-edit.json` is the explicit 133 changed position slots
(216–347 and terminal cap 349), not another procedural generation or an
extra scene. The other 217 positions, ordered indices and UVs are exact.
The existing fixed-position/index fingerprints of the R84b baseline must
match before applying this role edit; changing the baseline requires a new
audit. The terminal goes from `[.142612,-1.094502,-.555866]` to
`[.141612,-.901413,-.467866]` H; the fine strip remains shorter and tapered.

## Qualified scope and limitations

* Ordinary GLB actual selected #66 against the complete 73-strand/13-garment/
  head physical assembly retains all **677 original pair IDs** exactly,
  with 0 added or removed. This includes old upper layer contact; it is not
  a globally contact-free hairstyle. The edited ribbon has zero strict
  self, head, and cloth crossings. Its relative face normal minimum dot is
  0.792264 and minimum triangle area is 1.117e-8 H². No selected degeneracy
  or flip is introduced in this candidate.
* Only the actual #66 POSITION and NORMAL accessors change. The other 72
  physical strands, all 92 existing derived decorations, all colors/UVs/
  indices, real head and garment geometry, materials, node transforms, and
  56 true animation channels retain exact old values. This specific
  lining strand has no attached decoration. The selected actual ribbon
  against the entire head is 0 in both old and new in all nine verified
  facial morph weight combinations. No hair or cloth dynamic simulation is
  inferred from these static/pose checks.
* Actual fixed registered side source/old/new comparison, posterior x
  [300,450), rows [395,490), a local raw source foreground threshold and
  true visible physical-ID masks. Common visible rows only: fit 60 has
  MAE 16.19→9.66 px (64/95), fit 204 24.59→12.32 (91/95), fit 192
  17.37→6.96 (95/95), held 198 19.52→5.46 (95/95). All 95 source rows
  have foreground; visible model posterior IDs are absent on 6→31 of
  the 60-frame rows and 0→4 of the 204-frame rows. These missing dark/outer
  coverage rows are not counted as matching. The isolated actual visible
  pink return pixel counts fall 742→188, 906→306, 944→486 and 937→463,
  respectively. Small upper outward curl and insufficient overall dark
  mantle coverage remain visible. The probe only shows bounded improvement
  of the isolated strand, not a complete source hair silhouette fit.

## Reproduce

Start with the previous optional R84b role flag chain from
[front-lock-shape.md](front-lock-shape.md), including `--front-lock-shape`, and
add `--rear-return-shape` only for the R85 candidate.

```sh
flags='--ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --fringe-taper=shifted --glint-study=satin --cheek-fit --jaw-fit --neck-tone=short --jaw-ink --front-lock-shape'
node scratch/manju/tools/manju/check-layered-hair.mjs /tmp/manju-r84b-audit $flags
node scratch/manju/tools/manju/check-layered-hair.mjs /tmp/manju-r85-audit $flags --rear-return-shape
node scratch/manju/tools/manju/check-rear-return-edit.mjs /tmp/manju-r84b-audit /tmp/manju-r85-audit
node scratch/manju/tools/manju/export-semantic-morph.mjs /tmp/manju-r84b-glb $flags
node scratch/manju/tools/manju/export-semantic-morph.mjs /tmp/manju-r85-glb $flags --rear-return-shape
python scratch/manju/tools/manju/check-rear-return-shape.py /tmp/manju-r84b-glb/semantic-rig.glb /tmp/manju-r85-glb/semantic-rig.glb /tmp/manju-r84b-audit /tmp/manju-r85-audit /tmp/manju-r85-receipt.json
```

For the study renderer, use `STUDY_REAR_RETURN_SHAPE=short-return` with
`STUDY_FRONT_LOCK_SHAPE=collar-clear` and the frozen R77 source options.
Actual common-camera browser ordered head and 73 hair geometry receipt:
`86966e25921b167be33551a63b582284995fd67d930c7533af1c7ba7724f6319`.
Actual standard candidate GLB SHA-256:
`2121a8fd1813666699f9509f17d73209c525271c51ff18cab6d98ec6bb475742`
(8,419,408 bytes). The final ordinary loader's four checked source-camera
model/ID and two uncalibrated rear sample render pairs are byte-identical to
the independently reviewed pre-export physical candidate. Actual standard
loader fifteen expression images at three angles and two real clip samples
are also byte-identical to accepted R84b. The private
reference media and candidate renders are not in the repository.
