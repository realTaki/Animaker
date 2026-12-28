# Q9/e12 — Native anime character triangle and component census

**Observational source qualification — mixed, not a matched design experiment.** Which observed source architectures and semantic allocations help select a useful first budget? No fit, remeshing, quality ranking, causal comparison, role promotion or source redistribution was performed.

Read the [one executed notebook](experiment.ipynb), [exact numeric CSV](reference-census.csv), [scalar aggregate](receipts/aggregate.json) and [source-free numeric chart](figures/reference-census-board.png). The [creator and licensing catalog](../../../references/character-source-catalog.md) records the original links and exact input identities. Source-specific permissions and underlying independent rights still apply; no original files, textures, source-specific pictures, private material witnesses or geometry arrays are included.

## Actual scope and method

The frozen acquisition comprises 18 original files / 1,059,762,224 bytes (the later 27,580-byte Akane menu-only patch is excluded). It yields **16 representative full character records**: 14 direct VRMs, Akane PC 1.1 and Sick full native FBX assembly. Five alternative deliveries of already counted characters and two Siroino headless body variants are excluded from whole-character statistics. The source classes are 3 custom CC0, 4 game-converted, 8 VRoid-template, and 1 creator-claimed AI-generation source (process not independently demonstrated).

Count actual native indexed triangle equivalents (including hidden, overlapping and alternative layers, not a real-time GPU draw budget). Read exact GLB primitive/node material assignments and FBX authoring polygons; distinguish known face skin, oral, optics, ordinary ear, unresolved head, hair, hair/headwear mixed, body skin, clothes, separate animal ear/tail and remaining components. Count all the triangles once, preserving an explicit unclassified residual. FBX material sections proxy primitives and archive raster counts are not active per-model textures. Native weights, declared/humanoid/positively weighted joint counts, distinct target slots per rendered mesh node, actual nonzero positional targets, and real expression bindings have different meanings. Bone totals include accessories and dynamic joints. The native sources were inspected read-only; read-only Braid contributes scalar counts only. No restricted source image is included.

Hair is selected by actual source material or native explicit geometry, assisted by independent source scalar connectivity receipts on the 14 direct VRMs. Distinguish raw indexed connectivity, exact-position **vertex-connected masses** and shared-edge face islands. A connected mass can contain multiple visual locks; one artistic lock can contain separate shells. This is not a census of authored strand/lock count. Karyl's mixed atlas is partially classified; 14,884 residual triangles remain unclassified and its known 4,482 head triangles are an incomplete lower bound excluded from head summaries. The private material witness is not published. Lily's 75,598 triangles mix hair plus beret; they are excluded from pure-hair and hair-connectivity statistics. Unclassified body/clothing rows are not complete region estimates; zero in a semantic category may mean no separately identified triangles.

The sampling is a selected convenience roster with correlated source architectures, no population inference or art-quality labels. All eight VRoid-template rows share exactly 4,232 skin and 1,696 oral triangles; the two Miry hair variants also share strong topology correspondence. Treat these as related template choices, not eight independent design implementations.

## Native descriptive results

| Source class (whole characters) | Complete model T median [range] | Known-head T median [range] | Pure-hair T median [range] | Exact vertex masses median [range] |
|---|---:|---:|---:|---:|
| CC0 custom (3) | 54,413 [14,423–58,189] | 6,754 [3,022–18,234] | 9,134 [2,345–9,647] | 20 [7–61] |
| Game conversion (4) | 52,221 [28,039–94,722] | 4,892 [4,708–6,968], n=3 | 9,461.5 [4,568–14,825] | 14 [8–14] |
| VRoid template (8) | 41,751.5 [28,125–52,872] | 7,264 [7,138–7,483] | 21,922 [8,872–28,698] | 80 [60–132] |
| Claimed AI generation (1) | 181,335 | 8,656 (medium confidence) | Unknown: mixed 75,598 incl. beret | 268 mixed only |

Across the 16 full characters, the median is 42,554.5 native triangles (14,423–181,335). Head source classification is adequate for 15 (median 7,144 triangles); main skin n=15 median 4,232; pure hair n=15 median 14,825. Pooled hair totals would obscure source architecture:

- Game-converted sources: pure hair 14.23–20.48% of native total (median 16.63%). SilverWolf 8 masses / 8 edge islands, March7th 14/14, Carlotta 14/16, Karyl 14/47.
- CC0 custom sources: pure hair 15.70–17.73% (median 16.26%). Akane 20/26, Sick 61/63, GirlA 7/7.
- The eight correlated VRoid-template sources: pure hair 31.54–56.25% (median 53.05%), 60–132 exact-position vertex masses, not a mandated strand count.

Game-converted main skin where separable is 2,176/2,634/2,422 triangles (March7th/SilverWolf/Carlotta), with complete known heads 4,892/4,708/6,968. CC0 Akane true quadded main skin is 2,128 triangles, Sick 3,306, GirlA 2,510 including neck/upper chest; see [Q2/e18](../../Q2/e18/experiment.ipynb) for actual topology/control and attachment scope. Sick includes 18,234 head triangles with alternative optical layers; the count does not imply those are required. Real eye/lip opening topology and motion, not count alone, are a goal.

Independent Siroino headless bodies are 16,704/3,500 triangles (PC/Mobile); Akane PC is 54,413 versus distinct fallback 9,855 and Quest 14,940 deliveries, not three independent characters or equal capability. Sick full is 44,080 standalone +14,109 garment triangles =58,189. Native positively weighted bone counts are 156–494 game, 75–134 VRoid, 58–100 CC0; they include accessory joints. VRoid actual nonzero positional targets are 54–56 per rendered mesh-node target-slot sum; custom GirlA has zero, Akane whole 502, Sick whole 603. GirlA's 17 expression names have no actual bindings.

## Practical planning guidance

Use the observed class and silhouette to allocate the first budget. For a game-style initial pass, 2–3k triangles for main face skin, about 5–7k for complete anatomical/optical head and 4.5–6k compact hair (10–15k for a long layered/complex style) are practical hypotheses from these samples. A separate 3.5k mobile headless body suggests an economical skin start. Compact full deliveries at 14–20k are plausible, but the source records do not certify comparable visual quality or native capability. The user's 20k initial/40k early iteration/40–60k eventual targets remain role-specific budgets, not universal pass rules. Allocate clothes, hands, footwear, expressive joints and attachments from observed shape and required motion. Favor economical broad spans, then shape the visible and deforming regions. Detailed counts do not guarantee better art.

Use [Q3/e9](../../Q3/e9/experiment.ipynb) for real groom edit/visibility/contact studies and [Q4/e5](../../Q4/e5/experiment.ipynb) for actual semantic-loop preservation. The three previous role budget reductions rejected on strict native new-contact identities even when raw triangle counts dropped. A later matched same-role edit should compare held silhouettes, topology/interface, native skin/morph/UV, motion and physical contact together rather than fixing a global quota.

## Reproduction and acceptance scope

The [sealed provenance](receipts/provenance.json) preserves original source and code hashes, prior Q2/e18 helper/receipt dependencies and exact published CSV/chart. The original CSV uses standard CRLF record endings; the local Git attribute preserves those exact bytes. Owner independently recomputed all 23 category sums and every group statistic from the exact CSV and regenerated the original source-free chart **byte-for-byte**. This is independent aggregate arithmetic and chart reproduction, not a second original source inspection, full-census independent measurement, or fitted test. The source author and independent hair audits produced the original numeric observations; all original detailed records remain private external evidence.

```bash
python researches/Q9/e12/replay.py --out /your/new/numeric-audit
```

The notebook needs only the scalar CSV and archived aggregate/plot. Tested Python 3.14.4 with NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0 (see [existing source audit dependencies](../../Q2/e18/requirements.txt)) and Matplotlib 3.11.2 (see [notebook dependencies](../../requirements-notebook.txt)). For optional private source replay, keep the exact 18 normally acquired original files in a local flat roster and have the original three independent external hair-scalar receipts available in the order pinned in [aggregate.json](receipts/aggregate.json). Use explicit paths and a fresh output directory:

```bash
python researches/Q9/e12/replay_sources.py --inputs /your/local/originals --hair-receipts /your/qa-1.json /your/qa-2.json /your/qa-3.json --out /your/new/private-census --check-only
```

The actual input-only check passed all 18 originals, three external evidence receipts and pinned method/shared helpers. The archived path adapters enable a full replay without `--check-only`, but that original parsing was not rerun for this archive. Source-level intermediate receipts can contain local input metadata; retain externally. Use only lawful permission-compatible reads; source models are never emitted or copied to GitHub by the replay. This single observation record supports practical starting-budget decisions without an invented gate.
