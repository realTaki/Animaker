# Q3/e4 — Compositional editable hair: arch, lining and locks

**Current study: [experiment notebook](experiment.ipynb).** It presents the controlled geometry arms and measured actual known-model results, then runs the corrected AI-sheet pipeline with a common held panel roster and inline actual rendered projection-error overlays.

The three arms are (1) a closed radial cap, (2) an open-front cranial shell and inward nape lining, and (3) the compositional shell/lining with residual-selected tapered locks. They share a 1,680-triangle ceiling but differ in control counts and optimization effort. Two actual HJT parts are reported under six level training masks, two validation views, eleven main held and eight elevated-oblique held views; the full surface and actual depth provide evaluation only.

- [Frozen solver](compositional_hair.py) and [AI experiment runner](run_ai_hair_demo.py): current implementation, validated camera fields and offsets, abstention, fixed geometry holdout [3, 6].
- [Actual known-model aggregate](actual-summary.json): full recorded per-view and surface scores. Arch/lining reduce surface errors and pooled hole filling in both parts; extra locks help Lumine more than Ningguang. Substantial elevated false-filling remains. The original private fitting/evaluation driver has not been recovered; this is recorded rather than independently regenerated known-model evidence. See the [HJT catalog](../../../references/hjt/README.md).
- [Corrected AI-sheet receipt](corrected-sheet-receipt.json): actual three-arm regression on both genuine AI sheets. Clean nominal and clean estimated share fit panels; held scores are measured in both common gauges. Neither sheet improves over raw nominal. Entire sheets participate in camera estimation, and neither head silhouette is an isolated hair mask.

Previous generated-sheet scores used the wrong camera field names and in-sample geometry; their original OBJ, figures, and detailed analysis remain in Git history at `b8fa8faef7ec33bb758d3103e904ca9e59d45cd3`. The generated cranial shell was not a validated full hairstyle.

## Reproduce

From repository root with the optional notebook environment installed:

```bash
python -m pip install -r base/qa/requirements.txt -r researches/requirements-notebook.txt
jupyter execute --timeout=300 --output=experiment-replay researches/Q3/e4/experiment.ipynb
python -m unittest discover -s researches/Q3/e4 -p 'test_*.py'
```

Or run the fixed experiment directly with a fresh output directory:

```bash
python researches/Q3/e4/run_ai_hair_demo.py --output-dir /tmp/q3-e4-replay
```

The notebook reuses the actual runner and captures the exact evaluated projected silhouettes in memory while scoring; all 24 held raster scores were independently remeasured exactly from the captured masks. Actual generated panels and the three arms are displayed inline in the common estimated gauge. Absent repository images trigger an explicitly labeled archived display. The original known-model fit/evaluation drivers and private HJT source data are still needed for complete independent replication. No final full-hair quality claim follows from these component experiments.
