# Optional Face Lab parameterized face engine

A source-pinned, local-only adapter for toyxyz's [Face Lab](https://github.com/toyxyz/Anime-Character-AI-Guide/tree/22ed72c23f65a1c6ffe12110f6e3625a2ecdfd8e/Face_Lab/Engine). It offers editable named face and optical controls, ordered observed pixel landmarks/rails, source-conditioned fits and explicit mesh export. This is an opt-in forward/fit tool for qualified local face regions, not a complete skull, a full character, a rig, general reconstruction accuracy or a replacement for existing Animake carriers.

## Run from the project

Use the existing Node 22+ runtime; no npm dependencies, browser, GPU or network acquisition is needed. The 281 named controls (68 base + 213 detail) and original parameter dictionary (names, units, min/default/max) are in [Parameters.csv](upstream/Parameters.csv). Inspect the supported job schema and distinct procedural build/observational fit entry points:

```sh
node base/model/face-lab/cli.cjs --schema
node base/model/face-lab/cli.cjs --parameters
node base/model/face-lab/cli.cjs fit Job.json dist/face-review/fit
node base/model/face-lab/cli.cjs build Fit.json dist/face-review/rebuild
```

Create the owning project-local output parent first. Use a new destination each time; the adapter refuses an existing directory, and never writes into Git metadata. The fit formats are `face-landmarks/v1`, `face-pair/v1` and `face-lines/v1`; the forward build reads `face-lab/v1` returned settings. For a pair, retain one registered upright pixel gauge with explicit front/side points and source-visible feature paths. Optional right-side jawline samples exclude the separate midline chin endpoint. Keep missing or estimated observations explicit; don't substitute a generated preset for a source observation. Read the original schema before preparing a Job.

## Measure before fitting

Keep a small measurement table from a fixed camera gauge: observed landmark/contour or section, registered view, units and source value, normalized W/H relation, uncertainty/visibility, mapped parameter and residual. In particular measure interocular spacing, aperture width/height, eye level to chin, broad face width and nose/lip profile; record full crown-to-chin height, head width and front-to-back skull depth separately when real observations support them. For the latter, the current Face Lab is a local face-region engine, not a qualified complete skull. Use `eyeX`, `eyeW`, `eyeH`, `height` and named profile/feature controls according to their documented units, not an arbitrary slider guess. Keep unknown/inferred depth explicit, preserve immutable source measurements, then test sensitivity and bounded edits with a separate held report. A rejected fitted parameter vector is not evidence that the whole engine or all 281 controls are unusable.

The fit emits fitted settings, static/variant GLB, OBJ, numeric report and preview; qualified observed rails may add edit controls and comparison diagrams. The forward path emits an editable settings file, geometry, contour OBJ and variant GLB without re-fitting. `AnimakeReceipt.json` records upstream revision, input and output hashes, source lock and actual runtime. Child read/write permissions are scoped to the upstream source and run-owned temporary directory, with bounded execution time, required container checks, complete-export publication and cleanup on failure. These are engineering checks, not art or anatomy acceptance.

**Only procedural `lashPreset: 0` is available in this integration.** The upstream dictionary retains its historical option ranges verbatim; presets 1–12 requiring embedded indexed lash meshes are intentionally unavailable and rejected, not silently approximated. Branch style parameter controls and aggregate depth priors are distinct from those omitted geometry arrays. Retain qualified parameter revisions and compare an actual held wire/clay/semantic contour/physical-contact report before choosing a candidate for any role.

## Actual verification and limits

[Forward verification](forward-verification.json) records all five original-vs-adapted output files byte-identical on an upstream authored parameter roster with explicitly chosen procedural preset 0; the actual static mesh has 41,426 triangles and 17 primitives, and the exported variant model has 10 morph targets. This is engineering parity, not likeness or motion acceptance.

The [actual Q2/e27 source fit](../../../researches/Q2/e27/experiment.ipynb) uses two measured CC0 native source views: the original candidate has 42,114 triangles, finite arrays and actual front aperture IoU .8125, but rejects 2/4 due held outline/local chin and depth errors. The original independently decoded rest/Blink/Mouth_Open endpoints have zero strict skin self, skin-optical and skin-oral crossings and real eye/oral boundary cycles; that sampled technical scope excludes tangency/coplanar and general rig motion. The separate [forward replay](../../../researches/Q2/e27/adapter-forward-replay.json) reproduces its original parameter JSON and neutral OBJ byte-exact from the recorded Fit settings, with matching triangle/part/morph roster but a different full slider GLB SHA. No exact morph GLB parity is claimed, no additional fit was run, and no role defaults change.

## Exact source boundary and attribution

- Software: [Anime Character AI Guide](https://github.com/toyxyz/Anime-Character-AI-Guide), copyright (c) 2026 toyxyz, [MIT notice](upstream/LICENSE). Original authored parameter data and preset/aggregate prior content: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with [original licensing notice](upstream/LICENSING.md). The notices and source links apply also when distributing a model incorporating the licensed material; disclose further changes and retain attribution.
- [Source lock](upstream-lock.json) records the exact upstream commit, Git blob hash, byte count and SHA-256 for every retained dependency. All files except `model.js` are unchanged; the adapted model records both original and local hashes, omitted line hash/size and the two precise changes: remove the embedded indexed preset-lash geometry because its per-array provenance is not explicit, and reject nonzero effective lash preset at actual geometry build. The independent procedural path remains. Original [engine line](https://github.com/toyxyz/Anime-Character-AI-Guide/blob/22ed72c23f65a1c6ffe12110f6e3625a2ecdfd8e/Face_Lab/Engine/model.js#L311-L314), [source licensing](https://github.com/toyxyz/Anime-Character-AI-Guide/blob/22ed72c23f65a1c6ffe12110f6e3625a2ecdfd8e/LICENSING.md) and [source analysis](https://github.com/toyxyz/Anime-Character-AI-Guide/blob/22ed72c23f65a1c6ffe12110f6e3625a2ecdfd8e/Face_Lab/Analysis.md#L15-L23) remain available at the pinned revision.
- No example model, reference art, binary, UI, original external asset or unrelated repository content is included. This adaptation is independently documented; it does not imply toyxyz endorsement.
