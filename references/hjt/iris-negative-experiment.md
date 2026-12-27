# Iris-base inverse fit: negative controlled result

Same one authorized private known-geometry HJT study and catalog source ID
10000007. This note is only provenance and aggregate experiment metadata;
no game assets, copied meshes, textures, camera/shape parameters, images
or dataset. Game material belongs to its rights holders. No new downloads.

The observed source optical material contains two independent 60-triangle
iris-base components below separate star and small highlight overlays.
Actual isolated render masks show rounded base shapes; scene-visible holes
are occlusion by other optical layers, not necessarily physical holes.
The two base surfaces deviate from a best plane by about 1.584 mm maximum.
Each has 56 of 60 original triangles facing the front camera; only 47/50
triangle IDs are actually visible from the isolated front. Some real rear
views still show 4–96 source pixels. Retain actual missing-surface coverage.

Same fixed five real calibrated 2D training camera masks (0, +/-45,
+/-90), eleven actual held camera angles, same independently reconstructed
front chart and actual projected triangle-row silhouette support. Plane
(3 shape controls) versus shallow ellipsoid-cap graph (4 controls).
No true depth/source mesh in fitting. The plane has 24 of 97 actual
training row pairs per side with no forward-facing projected candidate,
so fails the declared visibility gate. The cap can cover all training
nonempty rows and is better on some training boundaries, but still fails
held physical shape. No radius or model was selected using held data.

- Isolated held: rejected plane IoU .5755, source coverage 58.27%, common
  visible depth MAE 0.9113 mm, actual visible source-to-nearest candidate
  mean 0.5196 mm; cap IoU .5912, coverage 59.55%, depth MAE 2.5152 mm,
  nearest mean 0.9318 mm.
- Actual held scene with original other components as evaluation-only
  occluders: rejected plane IoU .5842, coverage 59.84%, depth MAE
  0.5085 mm, nearest mean 0.4090 mm; cap IoU .4382, coverage 61.14%,
  depth MAE 2.6367 mm, nearest mean 0.6942 mm.
- The isolated original two iris components have zero strict crossings
  with the other source face parts. Rejected plane candidates also have
  zero, but cap adds 25 and 27 actual strict crossings with the other
  original face layers. No candidate is accepted.

Explicit postfit true-front-depth oracle, same two shape families (not a
2D inference method): true observed front depth fits the cap with opposite
curvature sign from the 2D silhouette-only solution. Oracle cap front
depth MAE .2501/.2662 mm versus plane .4425/.4435 mm. Held isolated cap
nearest mean .3619 mm but coverage still only 58.21%. The oracle cap
also intersects original surrounding layers (39/32 strict pairs).
Thus recovering correct front depth does not itself prove missing
perimeter/back-facing geometry, actual attachment, or a complete lens.
This negative is preserved alongside the positive planar EyeStar and
curved fine-crease results. Separately identifiable actual layer
correspondences and sufficiently observable surface domains matter;
Test additional informative observations before increasing complexity.
