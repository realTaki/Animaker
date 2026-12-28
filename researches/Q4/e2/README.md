# Q4/e2 — Attached lash clusters and eyelid motion

**Status:** active; actual motion comparison in preparation.

**Question.** Does separating individually attached lash tufts from the continuous moving lid curve preserve the character's open, closed and smile-eye designs without crumpling or detached roots at intermediate weights?

**Arms.** Use an actual Animake character head and its source eye appearance. Compare existing eyelid/lash deformation against a continuous shared eyelid curve with separately rooted tufts, and if warranted a state-specific folded/replacement tuft scheme with genuine geometric occlusion. Keep the same fixed optical geometry, open/closed target observations, cameras, animation samples and material/vertex identity. Use [Q4/e1](../e1/experiment.ipynb)'s sampled motion verification as a precedent, and [Q2/e2–e3](../../Q2/README.md) for the optical surface baseline.

**Metrics.** Per-root attachment error, retained visible eye/lash contours, component intersections and degeneracy, blink and smile-eye closure/intermediate visibility, actual optical occlusion, native reload and blind motion readability from fixed and held oblique views. Freeze thresholds and candidate identities before held evaluation. Source target images establish 2D intent; actual native geometry validates motion independently.

**Basis.** [KYS's attached-lash and eye-curve methods](../../../references/yskim-live2d-methods.md). The measured result will occupy the single current notebook.

**Actual target input.** [Original generated eye sheet](inputs/eye-reference.png) and [exact shared prompt and provenance](../inputs/pilot-expression-provenance.json) (one call, original PNG; target design art, not 3D truth). Its original neutral anchors are the registered Pilot frame crops described in the [spatial-cage study](../../../tasks/pilot/studies/spatial-cage/results/receipt.json). Verify non-target alignment and feature drift before extracting target deltas.
