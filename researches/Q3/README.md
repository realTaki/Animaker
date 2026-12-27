# Q3 — Editable hair geometry, topology and coupled constraints

**Question.** Can independent low-dimensional semantic hair components recover continuous actual multi-view form and physical layering, including observed split domains and compound cap/fringe, without excessive faces or hidden shape guesses?

**Hypotheses.** Row-conditioned support can better constrain tapered open-root/pointed shapes than sparse envelopes under known registration. Some actual sections fail a connected-section or single-radial-domain assumption; additional controls or per-ring collision clipping need not fix model class. Joint continuous controls with explicit layer constraints may reduce introduced kinks if physically feasible; local smoothness cannot prove global contacts safe.

**Metrics.** Held contour/depth/symmetric surface distance, observed hole false-fill, topology/active controls/exported triangles, tip/root semantics and actual seam/visibility; before/after real station curvature, frame/width/normal, strict layer/head/cloth contact on sampled poses, fixed roots and solver cost. Gate physically feasible shape plus visible quality; no new CC0 source or copied game geometry.

- [e1](e1/README.md): side-lock row inversion and connected-vs-branch ablation — scoped row-fit pass, branch rejected; independent Keqing all-run visual hull fails topology; smooth selected ribbon resolves that failure mode but fails true held depth/surface gates; on a separate strand, added calibrated image normals fail their incremental hypothesis against a strong mask-only baseline.
- [e2](e2/README.md): radial cap domain and physical-boundary observability — rejected; atlas only proposal.
- [e3](e3/README.md): continuous cross-layer clearance and constrained smoothness — actual-role source-stage diagnosis; local shape candidate rejected, no production update.
- [e4](e4/README.md): compositional layered editable hair (open-front arched shell + lower nape inner lining + residual-driven tapered bangs locks, `≤ 1,680 T`, pure CPU, mask-only) — completed positive: breaks Q3/e2 Lumine held hole false-fill wall (`99.99% → 4.69%`) and cuts 3D RMS/H `0.05788 → 0.03001`; cross-character Ningguang validates Layer 1 universally (`0.03310 → 0.02590`) and validation-gated Layer 2 selection.
