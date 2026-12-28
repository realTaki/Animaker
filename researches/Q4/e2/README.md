# Q4/e2 — Rooted upper eyelashes and independently shaped expression targets

Read [the executed experiment notebook](experiment.ipynb) for the actual study,
source drawings, six physical metrics, stock eye/whole-head comparisons and
decision. The same real Pilot rest geometry and native blink is tested in A,
a root-local bend in B, and separately extracted closed/smile source envelopes
in C. Both modifications are rejected. C restores closed black-ink thickness
and reduces smile contact pairs, but creates local near-collapse and self
crossings. None is a complete character likeness result.

## Reproduce

The linked role input is the retained original 23,118,640-byte Pilot R212
ordinary GLB (SHA-256
`debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede`,
historical role source commit `85942fc353253991212253b08758c6f223ea2e3f`).
Its existing moving lids, fixed optic, lower pieces, and authored three blink
morphs provide genuine geometry; original source bald video frame 240 SHA
`b044da81af95d0a1c6804500cab9b00b16c0456581e88774360816358907a749`.
Use the exact retained GLB as an external argument, not a surrogate.
The genuine one-shot generated eye expression [sheet](inputs/eye-reference.png)
SHA `605dab887b5e35854bf3aee477b8554b2657e80d96126998b021dd9f6cf5ec35`,
2172 × 724, supplies the source closed/smile observation; [shared exact source crops, generation prompt and provenance](../inputs/pilot-expression-provenance.json); its geometry and
camera are not a known 3D target.

From this experiment directory, with the repository's Python environment:

```bash
python workflow/replay.py --baseline /absolute/path/to/retained-R212.glb \
  --reference inputs/eye-reference.png --out /tmp/q4-e2-replay \
  --repo /absolute/path/to/animake
```

The actual run used Python 3.14.4, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0;
canonical strict crossing gate SHA
`21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8`.
Add `--capture` locally on the original PHX-style Linux stock Chromium
environment (Node v22.22.1, Three.js 0.179.1, esbuild 0.28.2,
/snap/bin/chromium and writable snap profile dir). Rendering uses an isolated
local browser process and the exact existing GLB animation mixer, no external
service. Other machines may have different floating-point and raster details.
C deliberately requires the frozen A/B first-result hash from the actual run.
The cached figures/results are actual historical outputs rather than a new fit.

`workflow/protocol.md` and `protocol-C.md` are the original preregistrations.
The initial driver had a variable shadow affecting only the reported eye width;
corrected driver generated both GLB candidates and private arrays byte-identically
before the first evaluation. The first syntax error ran no candidates (initial
prereg recorded corrected syntax before generation). Actual ordinary GLB
readback is authoritative; pre-export metrics are omitted apart from the
historical result hash in the notebook. The C protocol's "24" sample prose is
a counting typo: the fixed enumerated roster is 19 blink + 7 smile = 26 rows
per eye/arm including duplicated closed, 25 distinct poses. Every listed pose
was evaluated. No post-result threshold or candidate adjustment.

Method inspiration: KYS, [separate lash clusters](https://x.com/yskim_3271/status/2136737885365657658),
[closed/open/smile eye curve and independent optics](https://x.com/yskim_3271/status/2136039504838545451),
[separate physical/appearance components](https://x.com/yskim_3271/status/2130554283213082943).
These are reported Live2D workflow examples; the 3D physical test is original.

The C build was independently repeated in a clean temporary output directory
using only the exact frozen A/B inputs: C GLB
`78e43bb1fc622001fe88edcd4b1e8295da49053ba3bacf97bcfcfd2e0c96b3c9`,
C freeze `f6367b8999d45e94fbe96176989a220c6dca3f0de3e46eb543fb7c71fa8ba1e4`
and private build array SHA `577430c91d907ca7e3d96d25a1bb483651aa318e7d7159a9f1179a536fae853f`
all byte-identical. C protocol and construction driver were frozen before
candidate construction; actual scoring adapter was written against the locked
protocol after candidate freeze but before first evaluation. Both alternatives
are judged against their recorded gates, not retrospective threshold tuning.
Historical preexport AB-result SHA `126c8a109f12f3227b182c7f4d4acda7028831528de115083b94e732fa5cbac4`;
authoritative decoded result SHA `d7038ff179b72ac7764a95495b3aa130d889da5d40d47b3ea3ca1b3ce4179b82`.

Owner independent complete clean A/B/C build and physical scoring replay reproduced all three actual GLBs and all six numeric/freeze/readback JSON files byte-exact. See [owner clean replay](results/owner-clean-replay.json). The original verified stock captures are unchanged.
