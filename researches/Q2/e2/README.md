# Q2/e2 — Independent planar and curved thin optical layers

**Status:** completed; constrained, isolated known-geometry component gates pass in these cases. Not a complete eye, whole face, animation or art pass.

**Design.** Two separate observed EyeStar decorations, same five training and eleven held calibrated masks, compare a three-control plane versus six-control quadratic, and coarse/split planar mesh with shape fixed. Then test two separately observed eyelid creases with matched front topology, shallow plane versus cubic-X plus linear-Y depth, explicit fragmented-mask continuity hypothesis. Distinguish scene-visible and isolated-part masks; unknown covered pixels not forced background, true source depth only for evaluation. Preserve actual empty-view false-positive, boundary and host-contact gates.

**Evidence.** EyeStar scene held coverage 96.52%, IoU .9460, common depth .0297 mm, directed nearest .0263 mm; isolated counterpart comparable; coarse and further-subdivided planar projections identical at held sampling. Curved crease scene held IoU .5884 → .7755, depth .5016 → .2375 mm, nearest .3624 → .0983 mm at matched 34V/32T per strip, with zero strict host crossings versus 4/5 for planes. Small identified optical marks, not universal model.

**Sources and version.** [Thin patch results](../../../references/hjt/optical-patch-experiments.md), [crease follow-up](../../../references/hjt/crease-experiment.md), [role-free method/API and limitations](../../../base/fit/orthographic-patch.md); reusable API/tests/docs 2e48e87319bbf8bf105533932a84da05d6925298, isolated-source observation fingerprint d2889fbe99a9c62cee1a06af4065a968c7514abb6151fc531e33daf65240bae1 ([provenance](../../../references/hjt/manifest.json)). Preserve positives separately from negative iris e3.
