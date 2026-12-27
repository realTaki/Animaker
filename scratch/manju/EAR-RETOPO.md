# Optional ear retopology: independent geometric repair

The originally accepted semantic rig f96ecba remains available. Independent
strict triangle intersection QA later found 40 self-crossing pairs on that
otherwise correctly connected/exported neutral skin, around both inferior
ear roots. This is not a failure of eye or mouth morph structure;
their sampled moving skin regions were independent. The new optional
state is explicitly a different local ear topology and does not overwrite
that checkpoint.

Actual ear placement evidence from source frames 44, 86 and 90 supports
moving the ear target along the common head's anatomical +Z by 0.038 H
and down Y by 0.020 H. First, the same-topology ear shift preserved
the head and slightly improved held-out visible contour from 1.8159%
to 1.7927% H. The strict intersection repair then expanded the inferior
ear face region from 35 to 56 quads per side before subdivision, maintained
the measured local pinna silhouette and ensured concentric ring radii
decrease inside the true side-plane root region. An antihelix fork is
sculpted into the actual connected skin rather than a floating painted
ear. Source evidence supports placement, not exact inner-ear aesthetics;
its helix/lobe/tragus shape, neckline and brows remain imperfect.

The actual full new rigid mesh has 16,952 triangles, with the same
semantic four boundary loops 96 neck, 64/64 eyes, 32 lips and one
connected oriented component. Strict independent triangle tests over
the entire head (not restricted or exempted) go from 40 crossings to 0
with this expanded actual topology, and also give 0 on the optional
variant with the sculpted fork. No claim is made about near-tangencies,
coplanar overlap, other primitive interactions or untested animation
poses.

Actual 64 WebGL captures at the same 32 frozen calibrated bare-head
observations (23/36 angle bins, missing +15°–70°) show whole visible
skin contour error improves slightly:
22 fit 1.8172%→1.8011% H; 10 withheld 1.8159%→1.7899% H. This is
a small change, mostly ear placement and repair, not face identity
matching. Independent visual QA confirms actual ear location and
unfolded external outline better, but ear lobe hook, tragus and
inner fork remain less distinct than the source.

The explicit editable low cage and refined positions are saved in
`head-semantic-earfit-low.json` and `head-semantic-earfit-positions.mjs`.
They are the neutral output of the reproducible optional code below;
the validated old neutral asset and fixed morph route remain intact.
The alternate local topology deliberately has a distinct index hash.
The same alternate topology remains fixed across all of its expression
states, with fully supported portable glTF morph targets.

The regenerated actual ordinary GLB has 5,418,244 bytes, SHA256
9a2573762a8c54bf8a07b36d5fa55ab3393bf5b749a286c4a2c50a7b5b63696e
in the checked run. Actual glTF read-back verifies the same 28 changing
mesh primitives with four named morph targets, two animations, exact
POSITION deltas and AnimationMixer driving every target. Using an
independent strict gate, all 16,952 skin triangles give zero strict
crossings in neutral and at four explicit morph states (blinkHalf,
blinkNear, mouthSmall, mouthWide) plus equal-weight mixed adjacent
eye and mouth target pairs. Independent reviewer also tested the
five main states. Standard GLTFLoader-only real viewport renders
confirm all five named visible pose states without obvious iris/white
penetration. Near closed eye retains small slit. This is a structural
validation milestone; full-body skeletal rigging and ear art are not
complete.

Reproduce without Clay:

    node scratch/manju/tools/manju/export-ear-candidate.mjs /private/ear-candidates
    node scratch/manju/tools/manju/export-semantic-cage.mjs /private/earfit-asset --ear-retopo
    node scratch/manju/tools/manju/export-semantic-morph.mjs /private/earfit-rig --ear-retopo
    node scratch/manju/tools/manju/build-calibrated.mjs
    python scratch/manju/tools/manju/capture-face-calibrated.py /private/bare.mp4 /private/dense-camera/dense-cameras.json /private/ear-view --baseline semantic-full --candidate semantic-ear-retopo-fork
    node scratch/manju/tools/manju/build-morph-readback.mjs
    python scratch/manju/tools/manju/capture-morph-readback.py /private/earfit-rig/semantic-rig.glb /private/earfit-rig-preview

Use the independent strict crossing gate to test the complete head
primitive in that exported GLB and each named actual POSITION morph;
for mixed points set the neighboring morphs to 0.5 each. The resulting
GLB and all reference video/screenshots stay out of Git.
