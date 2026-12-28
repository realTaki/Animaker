# Q3 — Editable hair geometry, topology, and layered constraints

**Question.** Can low-dimensional editable hair representations recover multi-view anime hair silhouettes, interior face-window openings, and physical layering cleanly at practical triangle budgets?

**Hypotheses.** Row-conditioned support recovers tapered single locks cleanly; compound cap/fringe geometry requires explicit layered decomposition (open-front shell + nape lining + tapered bangs locks) rather than a single-valued radial disk; and coupled smooth clearance controls avoid kinks introduced by pointwise collision clipping.

**Metrics.** Held contour IoU, interior hole false-fill, 3D symmetric surface distance (RMS/H), depth MAE, topology/triangle count, strict self- and cross-layer crossings, and runtime.

- [e1](e1/experiment.ipynb): side-lock row inversion (positive); bifurcation negative; independent Keqing curled-tail, smooth distal-ribbon, known-light normal, and lower-cluster correspondence, prospective visible marker selection and targeted +2 view acquisition, two-pendant middle-section, and richer section follow-ups. Current notebook combines twelve Keqing/Ayaka stages plus the original actual Lumine side-lock/branch studies; shared original-source drivers are maintained.
- [e2](e2/experiment.ipynb): single-valued radial cap/fringe disk (negative: fills `99.99%` of held face-window holes).
- [e3](e3/experiment.ipynb): continuous cross-layer clearance diagnosis and exact actual replay on Manju R85 hair meshes; Barbara same-geometry normal transfer (3/6, rejected).
- [e4](e4/experiment.ipynb): compositional layered editable hair (open-front shell + nape inner lining + residual-driven tapered bangs locks, `<= 1,680 T`, pure CPU, mask-only) — **completed positive**: drops Lumine held hole false-fill `99.99% -> 4.69%` and 3D RMS/H `0.05788 -> 0.03001`, cross-tested on Ningguang (`10000027`) and negative corrected geometry-held AI-sheet comparisons, with actual visual evidence inline.
- [e5](e5/experiment.ipynb): multi-primitive compositional hair — **research scaffold, not production**: known-model package improves held IoU and surface RMS under a common ceiling, with cap hole-fill regression, floating masses and elevated-view failure. Retrospective Ningguang switch comparison is not a matched causal ablation; historical author proof and actual current-layout AI replay with strict discrepancy recorded.
- [e6](e6/experiment.ipynb): fringe that keeps the brow visible in profile — **negative as a rule**: none of four fringes passes on both Willow and Pilot. A thin strip close to the forehead plus temple locks follows the held drawings best; the drawings themselves show the brow by drawing it over the hair.
- [e7](e7/experiment.ipynb): actual compact editable hair-card representation. Root-axis + rotation-minimizing transport improves relative orientation on both models; absolute B gate 0/4, direct CHARM extractor 0/7. Full CPU replay exact; neural inference not measured.
- [e8](e8/experiment.ipynb): one large hair sheet vs. separate locks, built from a drawing — **mixed**: locks won 14 of 16 blind pairs (AI judge), match the drawn tips and run faster, but their outline at untouched angles is 0.9 points of head height worse.

- [e9 — Editable groom control and reuse](e9/experiment.ipynb): actual six native locks, closed paired-rail cubic crescent versus flat card, relative shape gains on both roles; absolute 51/59 reject and three new Willow contact categories. B root-cap orientation caveat; no donor transfer. Group G2.
