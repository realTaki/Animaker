# Q4/e3 — Modular teeth, tongue and joint-based oral motion

**Status:** active; baseline acquisition and matched geometry experiment in preparation.

**Question.** Do reusable physical teeth and tongue, a fixed upper dentition and correctly hinged lower oral assembly improve open-mouth behavior on the previously verified shared Pilot oral cavity? Can bounded surface relief add readable detail after the base shapes are established?

**Arms.** Use exact historical R194 actual Pilot integrated oral geometry and native `Lips_part` target from [Q4/e1](../e1/experiment.ipynb). Preserve its head, existing aperture morph and material channels. Compare the original structure to the same authored modular oral parts with a simple non-joint motion baseline and an anatomically plausible jaw-pivot lower assembly. Place the upper teeth in the skull coordinate system and couple lower teeth/tongue to the jaw, with controlled local adjustments if needed. Compare matched base vs bounded relief as an explicit secondary arm when actual image normal cues are available, using [Q2/e10](../../Q2/e10/README.md)'s geometric principle. Previously generated neutral Pilot art anchors design; real newly generated mouth expression proposals are independent 2D targets rather than ground-truth physical anatomy.

**Metrics.** Exact retained head/morph/index identity, fixed upper/skull and lower/jaw attachment, oral-part contact and crossings, lid/lip aperture, closed-mouth visibility and bite, intermediate-weight lower motion/teeth/tongue placement, actual held front/oblique viewport (including clay), and editable parameters. Compare the actual same-pose original and matched candidate; report physical gates and visual target agreement separately. Keep historical geometry externally sourced and preregister the actual candidate protocol before fitting.

**Basis.** [KYS's reusable oral design and jaw method](../../../references/yskim-live2d-methods.md). Q4/e1 already established actual coupled cavity behavior; e3 investigates added oral components and attachment/motion.

**Actual target input.** [Original generated mouth sheet](inputs/mouth-reference.png) and [exact shared prompt and provenance](../inputs/pilot-expression-provenance.json) (one call, original PNG; target design art, not 3D truth). Its original neutral anchors are the registered Pilot frame crops described in the [spatial-cage study](../../../tasks/pilot/studies/spatial-cage/results/receipt.json). Verify non-target alignment and feature drift before extracting target deltas.
