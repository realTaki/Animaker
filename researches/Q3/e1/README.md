# Q3/e1 — Real hair shape, correspondence and observable acquisition

[**Open the current experiment notebook**](experiment.ipynb) for every actual study, original source/candidate comparison inline, methods, measured results, and executable replay. The study family covers 12 distinct actual Keqing/Ayaka stages; the earlier separate side-lock row/branch experiments are documented in the [HJT technical results](../../../references/hjt/experiments.md) and [negative cap/branch observations](../../../references/hjt/hair-reconstruction-negative-method-note.md). The current notebook includes those original actual Lumine comparisons and measured receipts; the [shared actual native workflow](../lumine-hair-workflow/README.md) contains their recovered original driver and external replay commands.

The single run.py dispatches the twelve actual source stages. The archived original five (cluster, correspondence, oracle-ids, visible-ridges and adaptive) replayed fully, with 86/86 training PNGs and all deterministic outcomes matching. The additional visible-selection stage replayed its 16 actual RGB/ID images, observation records, point arrays and all measured held fields exactly using the original external manual selection. The four earlier stages (visual-hull, smooth-distal, known-light, rich-section) retain original independently audited results; their clean observation preparation reproduced 14/14, 7/7, 61/61 and 61/61 inputs, three cut mesh semantic arrays and both image-derived cue arrays exactly. We checked the new verifier against all four original actual result files and the six existing completed replays/receipts. The targeted-side follow-up replays the prior visible-selection stage, then the two equal-budget additional view policies. The four new actual training screenshots, the selected candidate points and held deterministic metrics reproduced exactly in the separate clean stage replay. All eight preregistered sparse marker gates passed; this does not establish whole-hair reconstruction. The new two-pendant middle-section fit compares masks alone with the targeted solved-point anchors. Actual original strict result is negative (6/10); independent clean source input preparation reproduced all six training files and 26 observation arrays, not a second historical fit/held evaluation. No fresh full twelve-stage fit has been performed.

## Inputs and original-source replay

Python 3.12.16, Blender 4.3.2, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0. Install requirements.txt and the shared optional notebook dependencies (../../requirements-notebook.txt). Original source/semantic hashes, actual study gates and author replay receipts are in receipts/. Input assets are external, exact and independently obtained:

| Source | Catalogue | Original FBX SHA-256 |
|---|---|---|
| Keqing Default | [HJT 10000042](https://hjtstudio.com/gi/10000042) | d81bf28408a687df95c607675b2253b09caa72c2447e1e9a062d319b7ee2b5da |
| Ayaka Default | [HJT 10000002](https://hjtstudio.com/gi/10000002) | 857711f8dae8593c15ab3753fab943363519cbf33cbec09d559facdee7836b10 |

For correspondence, the original external 172 manual RGB marks (SHA-256 3d53f3a4f5599a418c031f31c3ee33ea5a443aa605e88663ed22ed5b3055205b) are an object with labels M/X/L/R, query rows [46,54,62,72,84,104,130,160,200,260,320], six view entries containing rows of nullable integer marks, claimed/effort/time metadata. For visible-selection, targeted-side and two-pendant, the separate original external manual 16-mark JSON (SHA-256 edf77fa0ddc2bd98a52e91afe57febe9de8944b28e32309009021c26a5948234) contains a markers array of marker CkMj, component (0..3), view (0..3), pixel [x,y], rationale; target, method, effort and time metadata. The targeted-side stage uses the same 16-mark input and automatically replays its visible-selection prerequisite. Two-pendant likewise executes both prerequisite stages before fitting the two selected middle spans. New annotation is a separate experiment. Other stages require neither manual file. Actual original source meshes and annotations are external; the single ordinary-render composite is an analysis figure, not source data.

Run from this directory (use a fresh external workdir).

```bash
python run.py --stored-results
python run.py --study visual-hull --keqing-fbx /private/Avatar_Girl_Sword_Keqing.fbx --workdir /tmp/new-q3-hull
python run.py --study visible-selection --ayaka-fbx /private/Avatar_Girl_Sword_Ayaka.fbx --visible-marks /private/visible-marks.json --workdir /tmp/new-q3-visible
python verify_replay.py --workdir /tmp/new-q3-visible
python run.py --study targeted-side --ayaka-fbx /private/Avatar_Girl_Sword_Ayaka.fbx --visible-marks /private/visible-marks.json --workdir /tmp/new-q3-targeted
python verify_replay.py --workdir /tmp/new-q3-targeted
python run.py --study two-pendant --ayaka-fbx /private/Avatar_Girl_Sword_Ayaka.fbx --visible-marks /private/visible-marks.json --workdir /tmp/new-q3-pendants
python verify_replay.py --workdir /tmp/new-q3-pendants
```

For all twelve: use --study all, both FBXs, both --manual-marks and --visible-marks, and a new outside-repository workdir. The verifier validates every declared completed stage's actual result hash, method roster and measured scalar/gate outcomes. Original deep artifact verification is available via private original directories for compatible original stages. Do not interpret aggregate inspection or incomplete preparation as a refit. See run.py --help for individual stage names. The current manifest checks the original source and numerical evidence.

The original actual early-stage reports and previous consolidated cluster and acquisition summary remain in Git history; the current notebook and actual code supersede their duplicated narrative. Current two-pendant source archive SHA-256 b243a62ed2145e86f99388f7359aad497f9e0b7a6a50247bd5dc95250e5dc455 (manifest b9a4a918cdeb72e93baf37f30e29dbc7f74dfef5937b2db003c499a779f5cd10). Original extracted source-model identities and all historical measured outcomes are unchanged.

Current actual composite joins the prior A–F (SHA-256 811c3d4c1a04cf678db928c33d06866a5e8924245ae29b51832b965006e6c131) and ordinary rendered G (SHA-256 8eb789e05d3084d56e5a0725011841f5657153cc4d3a76f3072d565563c67ba1) at the same original 1320-pixel width; no geometric rerender or per-view registration change. The G portion compares only the declared middle span.
