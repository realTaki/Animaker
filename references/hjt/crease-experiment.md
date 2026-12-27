# Follow-up metadata: independent upper-eyelid crease layer

Same authorized private known-geometry HJT study, source site ID 10000007
and disclaimer already recorded in the reference catalog. No new game
asset downloaded, no game meshes/textures/images/parameters distributed.
This is a private analytical example, not a public model or training set.

- Actual Face_Eye 1,430-triangle region contains a 1,390-triangle primary
  connected region and two separate 20-triangle entities (positional
  connectivity). Actual isolated renders indicate these two small
  components are the fine upper eyelid crease marks below the brows, not
  the principal dark lashes, full optical shell or skin. Observed source
  components deviate from a plane by about 1.44 mm in PCA maximum distance.
- Same 5 actual registered training cameras (0, ±45, ±90), 11 held camera
  angles, two independent component category masks. At front, the
  scene-visible masks have 2 and 3 unobserved columns; isolated-part
  masks only 0 and 1, respectively. Do not conflate missing visible
  pixels with geometric absence. The continuous strip was an explicit
  component-identity hypothesis; raw mask holes/gaps were never filled
  for fitting.
- Original independent candidate uses 34 vertices / 32 triangles per
  strip, same front centerline profile and topology for plane (3
  depth controls) versus cubic-X + linear-Y (5 depth controls).
  In actual scene held evaluation, plane region IoU .5884, true visible
  coverage 64.96%, common depth error 0.5016 mm, visible-source nearest
  mean 0.3624 mm. Curved candidate yields IoU .7755, coverage 88.75%,
  common depth error 0.2375 mm, visible-source nearest mean 0.0983 mm
  (P95 0.3060 mm); 98.65% actual source points within a one-pixel mask
  tolerance. A one-pixel tolerance is reported separately from exact
  region coverage, not substituted for it.
- Independent isolated-part held test: plane IoU .5844, coverage 65.95%,
  depth error 0.8037 mm, nearest mean 0.3606 mm; curved IoU .7988,
  coverage 89.22%, depth error 0.2641 mm, nearest mean 0.0908 mm (P95
  0.2532 mm), one-pixel source coverage 98.81%. Six truly empty
  instance/held views have zero erroneous projected pixels. Empty/empty
  cases are not awarded a synthetic ordinary IoU score.
- Actual exported curved-strip meshes each have a single open boundary
  loop, no orphan vertices, non-manifold edge, degenerate/reversed
  triangle or strict internal crossings in the tested local domain.
  Static true original surroundings used only for evaluation: original
  crease pieces 0 strict crossings; independently recovered planar
  scene candidates 4 and 5 crossings with skin, curved candidates 0
  and 0. Isolated-plane candidates 3 and 3; isolated-curved 0 and 0.
  Combined actual independently reconstructed thin EyeStar plane pair +
  crease curve pair, 4 meshes, all 6 mutual strict pairs zero and all 4
  against unchanged original other face parts zero. This is not a
  minimum-clearance, coplanarity, or expression/rig proof.
- Shape choice matters: the adjacent independently observed EyeStar layer
  was almost planar and benefitted from the 3-control plane, whereas
  this real curved strip needs the curved model. A generic planar
  surface for all eye components is not supported. All true source 3D
  and held views used only after the fit freeze. Known semantic category
  isolation and exact camera calibration are strong oracle observation
  assumptions, not a demonstrated arbitrary RGB/video process or
  whole-head/eye reconstruction.
