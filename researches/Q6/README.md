# Q6 — Coherent style drift and reference-cluster selection

**Status:** planned.

**Question.** When AI-generated views of the same character drift into distinct but internally coherent visual styles (e.g., Q-style vs. standard proportions, different eye shapes or hair volumes, as seen in the [Willow Gemini alternatives](../../scratch/willow/inputs/README.md)), can an agent cluster views by style compatibility and select one consistent cluster instead of averaging incompatible shapes?

**Approach & metrics.** Compare style-consistent cluster selection against naive pooling and shared-shape + style controls on cluster purity, facial/proportion fidelity, held 3D error, and abstention when target style is ambiguous.
