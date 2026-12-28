# Q5/e5 — Staged AI reference preparation and semantic eye layers

Open the one executed `experiment.ipynb` for the matched actual study. The original two role references are registered in `tasks/`, while the eight **actual first-party generated** outputs here are preserved byte-for-byte with their prompts, timestamps, source hashes and dependency order; no rerolls. The role images are not proprietary game-model assets or 3D ground truth. A uses one request per role; B uses three, so this is a practical workflow comparison rather than an equal-compute causal test. No hidden eye/profile correctness or full model reconstruction claim.

- `preregistration.md`, `prompts.json`, `prereg.sha256`: frozen actual acquisition plan and primary rubric/secondary proxy rules.
- `raw/` and `receipts/`: exact eight obtained outputs and acquisition receipts; `acquisition-seal.json` records exact ordered references and timing. Model revision/seed/cost not exposed by built-in tool. All successful outputs are retained even if unusable.
- `blind-review/roster.json`, `rubric.md`, fixed independent review and `sealed-review-key.json`: logically opaque final identities before review; exact raw inputs can be materialized from source role anchors and the raw outputs by SHA, so the temporary blind copies need not be separately archived. One independent reviewer and explicitly identified nonblind author adjudication; preserve disagreement as unknown.
- `mask-diagnostics.json`, `masks.py`: fixed nominal 4×3 crops, chroma masks and layer-containment proxies; never register each feature independently or treat inferred hidden content as known geometry. The posthoc `title-leakage-diagnostic.py` and JSON document title glyph contamination in three sheets, explaining why a nominal raw mask ratio is not a physical pupil-overlap measurement. The preregistered crop, thresholds and score remain unchanged. `secondary-source-context.json` covers optional unconsumed Manju video frames and limits.
- `result.json` and `comparison-board.jpg`: locked visible comparison and actual nominal-layer overlap. No synthetic substitute, no raw game mesh or texture, no stochastic regeneration necessary to reproduce the result.

## Replay the actual data

In the existing Python environment with NumPy, Pillow, SciPy and a Jupyter reader:

```sh
python verify_immutable.py --repo /path/to/animake
python masks.py --root . --out /path/to/new-mask-diagnostics.json
python title_leakage_diagnostic.py --root . --out /path/to/new-title-diagnostic.json
python score.py --root . --out /path/to/new-result.json
python make_board.py --repo /path/to/animake --out /path/to/new-comparison.jpg
```

The exact preserved real acquisition output bytes are the input, not an attempt to reproduce an opaque random image generator. `seal_acquisition.py` and original raw receipts show how the author sealed the result and randomized the logical blind pack. `make_blind_board.py` uses the existing frozen opaque roster, not a new assignment. A local font-resource failure during preview-only materialization did not alter any raw render, acquisition, opaque ID or scientific decision (`blind-preview-repair.json`). `verify_immutable.py` verifies the external role anchor and preserved raw references/call lineage; no API call is made by these replay scripts.

## Source methods and scope

[KYS staged face preparation](https://x.com/yskim_3271/status/2135921328087793844), [flat/structural guides](https://x.com/yskim_3271/status/2135921331757879525), and [staged eye extraction](https://x.com/yskim_3271/status/2130554283213082943) motivate the question. These are practitioner proposals, not independent proof. Existing Q5/e3 compares two sources/anchors, while Q5/e5 evaluates sequential semantic task decomposition starting from exactly the same visible anchor. Q2/e9–e10 separately test estimated normal cues on physical geometry; Q5/e5 does not substitute image-layer alignment for a 3D fit. Original source pixels are visual observations; guide profile and hidden eyeball completion remain estimated.

## Actual independent visible measurement and decision

The frozen [opaque independent review](blind-review/reviewer-qa62.json), SHA efca0f5f…, rated all 48 fixed visible-part items across four final sheets before the reveal. The later nonblind author adjudication agrees (no unresolved disagreements); it is not a second independent review. All eight original single-call generated image files and both exact original role anchors match their locked digests. Logical opaque files remain reconstructible from the roster and raw inputs without a duplicate image archive.

The registered result is **2/4 rejected**: one-shot A has five visible contradictions; staged B has six (Willow 1→2, Manju 4→4). Manju gains the specific opposite-eye side interpretation, but worsens iris/face tilt and same eight matched visible landmark errors; Willow adds a duplicated glint and worsens matching. On the matched eight marked source features, A→B normalized mean error Willow .573%H→1.203%H, Manju 2.138%H→5.433%H. Generation uses actual one versus three calls per role, eight successful calls total, Willow 45.222→89.294 s and Manju43.962→101.356 s. This compares practical staged versus one-shot workflow, not equal compute or hidden 3D truth.

The nominal fixed-grid direct-use pupil proxy (Willow .843→.762; Manju1→.653) is contaminated by actual title glyph leakage, as the separate diagnostic shows. Preserve the original preregistered scores and fixed masks: this is useful evidence of how ready the raw sheets are for downstream automatic extraction, not a valid isolated physical-pupil displacement measurement. No posthoc crop replacement, no per-feature registration, no source or model reconstruction claim.

Use the existing single source anchor and common output registration; choose staged generation when it gives a concrete visible consistency or semantic-separation benefit, with actual intermediate checks. Treat deterministic segmentation as a separately verified extraction step and keep ambiguous hidden features unknown. More image-generation calls alone did not preserve these two designs better.
