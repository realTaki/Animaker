# Private known-geometry reference: one HJT sample (metadata only)

**Reference identifier:** HJT Wardrobe / Genshin, index 10000007 (Lumine),
public reference page https://hjtstudio.com/gi/10000007 . Source provenance
and the site's fan-archive disclaimer: https://hjtstudio.com/sources .
The study isolates individual layers from a publisher-owned asset in a fan archive.
Source rights and publication scope follow the [HJT catalog](README.md) and
[licensing policy](../../docs/licensing-and-provenance.md).

## Physical observations

The sampled head subset is an open layered visible surface: Face front shell, Face_Eye surround (a distinct
surface region), Brow, EyeStar, iris-glint-related details, upper neck/body,
and separate hair pieces. Source head subset inspected: 4,190 vertices /
5,633 triangles. Each of the two thin EyeStar study pieces has 32 source
triangles. These are **star-shaped optical decorations**, approximately planar in this sample.
The original authoring workflow is unknown.

## Controlled aggregate results

All quantities below are from one known-mesh private experiment with
registered orthographic rendered observations. Fit/holdout rosters fixed in advance. Exact source depth/mesh is
held outside 2D fitting unless explicitly noted as an oracle. Semantic
raster IDs provide known observation classes.

- General hull: six horizontal vs six mixed-elevation training views,
  eleven held views. Whole visible head/hair held mask IoU 0.9068 vs
  0.9130; common visible depth MAE 11.22 vs 10.44 mm. Concave eyes/face
  remain inaccurate. Both simplified hull candidates fail the topology
  gate; a closed-volume interpretation is inappropriate for an open
  surface with missing skull.
- Wide Face_Eye front chart (205 V / 321 T) with known true correspondence
  oracle: held region coverage 66.71%, common visible depth error
  1.261 mm and directed visible source-to-surface nearest mean 1.290 mm.
  This uses oracle correspondence as an upper bound.
- Direct RGB LK across 45/90 degrees: 5 retained correspondences,
  post-fit true reprojection MAE 92.58 px and none within 3 px. Consecutive
  35 training-frame chain (5–10 degree intervals, held angles excluded)
  yields 68 endpoint matches, true MAE 4.97 px, but reconstructed
  Face_Eye held nearest mean 12.11 mm and region coverage 38.6%.
  Known side-identity continuity does not fix sparse spatial coverage.
  Replacing the same sparse correspondences with exact projections still
  gives nearest error around 12 mm. More complete oracle support and
  sufficient shape freedoms both contribute.
- Registered 2D visible Face_Eye/Face seam, no true-depth input:
  12 global controls on the same chart improve actual held coverage to
  59.2%, nearest error 4.802 mm and common depth error 8.204 mm.
  More localized 12 controls fit training curves better but regress held
  geometry (nearest 8.12 mm); adding internal optical-layer attachment
  boundaries to the skin chart also regresses overall visible coverage
  and depth. Evaluate separate optical surfaces independently.
- Independent thin EyeStar patch with two separate 3-parameter planes,
  five training camera masks (0, ±45, ±90) and eleven held cameras,
  true source depth excluded from fitting: scene-visible semantic
  coverage 96.52%, IoU 0.9460, common depth MAE 0.0297 mm, and directed
  visible source-to-surface nearest mean 0.0263 mm. Isolated-part mask
  observation gives independently 96.10%, IoU 0.9447, depth MAE
  0.0493 mm and nearest mean 0.0307 mm; eight actual empty back-facing
  instance/held observations have zero false-positive pixels (empty/empty
  is excluded from ordinary IoU averaging). A six-parameter quadratic
  per piece is slightly worse on actual held depth. The unrefitted
  coarse representation is 92 V / 88 T, versus 270 V / 352 T with
  redundant planar subdivision; actual held projection masks are
  identical, common depth differs by at most 0.000024 mm. Actual candidate
  two open boundary loops, no non-manifold edge/degenerate/reversed face
  or strict internal triangle crossing in the tested mesh-local domain.
  A one-piece +1 mm front-depth edit preserves XY, topology, normals and
  the other piece; fixed ±45 projection moves about ±1.03 px.

## Design implication and limits

Represent and fit semantically meaningful layers with a shape family
appropriate to their actual geometry. This sample demonstrates that a
small independent planar patch can be recovered much more precisely
than a large weakly constrained face chart. The result supports a planar family for these isolated decorations. Whole-face
reconstruction, camera/segmentation estimation, optical appearance, eye motion,
expressions and complexity trade-offs require their own studies. The original
implementation has role-neutral numerical fixtures. Examine actual character
designs separately.
