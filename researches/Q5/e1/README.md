# Q5/e1 — Coarse-model reprojection for inconsistent accessory placement

**Status:** active — real-data repeat assigned.

**Question.** Can semantic-part reprojection from a coarse 3D model distinguish an actual accessory-side conflict from normal occlusion or insufficient observation?

**Next experiment.** Use actual Fischl accessory geometry and rendered observations with known orientation and visibility, paired with genuine AI-generated multi-view reference images. Compare coarse-3D consistency and uncertainty-aware visibility against a matched image-based baseline. Use held views to assess conflict identification, chirality, localization, false correction and abstention coverage. The existing [Willow inputs](../../../scratch/willow/inputs/README.md) form a separate real-input challenge, where ambiguous details may remain unknown without independent 3D verification.

The experiment addresses local semantic consistency rather than [e3's single/two-anchor generation comparison](../e3/experiment.ipynb) or [e4 temporal change detection](../e4/experiment.ipynb). The earlier synthetic check (historical label `Q1/e3`) remains in Git history. The real-data protocol and measured evidence will replace this queue entry when available.
