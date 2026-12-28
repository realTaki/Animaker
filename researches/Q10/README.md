# Q10 — Editable semantic appearance on fixed 3D geometry

**Question.** Which combination of surface-attached pigment, stylized shadow fields, authored normals, and optional lighting produces coherent and editable anime character appearance while preserving an independently evaluated physical model?

**Hypothesis.** A color region attached to a semantic surface can express design-specific cheek, lid, iris and neck shading more consistently than a generic normal-light threshold when the reference contains persistent graphic shadow shapes. Dynamic lighting and outlines can remain independently adjustable layers. Compare fixed-geometry baselines and identical cameras, preserving the existing topology, optical components and material/rig contracts.

**Metrics.** Actual observed-region color and mask agreement, unseen-for-appearance view comparisons, component and accessor identity, texture/UV mapping, ordinary-loader appearance fidelity from additional directions, and motion/light responsiveness when required by the intended asset. Distinguish source-image appearance matching from physical geometry recovery and from predicting scene illumination.

- [e1 — Fixed skin pigment on the original Willow carrier](e1/experiment.ipynb): exploratory source appearance (four fit and two appearance-check frames) improved the two observed shade-region IoUs from .374/.243 to .780/.804; the prospectively frozen eight-camera static export comparison passed ten numeric gates and all eight independent visual pairs. All 47 original accessors and geometry stayed exact. The measured scope is fixed surface color and standard-loader portability; whole-face art and dynamic light response are separate questions.
- [e2](e2/experiment.ipynb): smooth lighting normals on actual Willow/Manju (default rejected 7/8 numeric gates; half reduces stray patches, nose relief tradeoff; blind readability prefers Laplacian). An independent [second run](e2/second-run/README.md) on the exported characters also rejects the default: fewer stray patches, but no nose shadow at any light direction.
- [e3 — Ink outlines from an enlarged shell on whole heads](e3/experiment.ipynb): completed, fails as registered. All torn corners close (420 and 110 to 0), yet 2 to 7% of the outline still has no ink, almost all of it where a neighbouring part covers the shell.
- [e4 — Painting a computed head from four level pictures](e4/experiment.ipynb): letting the front picture own each whole eye removed the doubled eye corners on Pilot, Manju and Willow without harming the front view. A flat shade under the jaw cleaned up the chin on all three, but was wrong on one of two known heads, so it stays a style choice.

- [e5 — Semantic lighting and stable face readability](e5/README.md): planned, source-method group G5.
