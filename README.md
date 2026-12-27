# Animaker / Pilot

Build the Pilot reference character with Three.js; Clay is optional.

```sh
npm ci
npm test
npm run build
```

Open **`dist/index.html`** to inspect the accepted Pilot GLB with the ordinary Three.js glTF loader. The model is embedded, so it works by double-clicking the file, with no server or network. Drag to orbit, choose an actual animation clip, or use the physical blink and mouth controls. Use **`dist/anime-pilot.glb`** in a DCC or game engine.

- **Asset only:** `npm run export` (`export:glb`, `export:portable`, `export:cage`, `export:fixed` are aliases). All use the same release build and verify the accepted bytes, real eye/ear/mouth topology, skin and clips. `dist/anime-pilot-portable.glb`, `dist/anime-pilot-fixed.glb` and `dist/anime-pilot-quad.glb` are byte-identical compatibility names. `npm run audit:current` checks the existing canonical file without regenerating it.
- **Anime renderer:** `dist/anime-pilot.html` retains the project’s non-photorealistic rendering. Its default is the editable head and true eyes/lids, with different materials and runtime secondary motion. Build just that optional preview with `npm run build:npr`.
- **Historical stages:** use explicitly named `export:legacy:raw`, `export:legacy:portable` or `export:legacy:fixed` for the old working GLBs in `dist/legacy/`. `export:research:cage -- --levels=0` is the separate diagnostic path. It writes to `dist/research-cage/`, never to release GLBs. A new model must pass independent verification before the expected identity in `reference/pilot/current-profile.mjs` can change.
- **Browser acceptance:** `python tools/qa/check-current-pilot.py dist --chromium /path/to/chromium --software` opens the built file itself, checks the exported byte identity, actually plays two animation clips and renders the blink and mouth shapes. It requires Python Playwright and Pillow.

- **What changed compared with the earlier drawing?** The geometry selector switches between the physical and legacy drawing modes. Open `?legacy=1` to start in the earlier mode.
- **Measurement cameras:** `?plate=1&cage=1` keeps the fixed orthographic camera on the physical character. `?plate=1` alone preserves the historical drawing baseline. The *Bare sculpt* style is a legacy surface study, not the physical ungroomed-head toggle.
- **Optional browser smoke:** With Python Playwright, Pillow and Chromium installed, run `python tools/qa/check-preview-entry.py dist/anime-pilot.html`; use `--chromium PATH --software` on a CPU-only machine.

See [the Pilot character layout](reference/pilot/README.md), [migration notes](MIGRATION.md) and the shared workflow on main. Andrew DiZenzo’s MIT license is retained.

For portable hair color and the offline rebake recipe, see [Hair paint in a standard glTF viewer](docs/portable-strand-pigment.md).

## Evaluation reference inputs

The role’s private [reference input archive](inputs/README.md) separates original creator visuals, generated reference sheets, turntable footage and topology illustrations from modeling and QA outputs. All media have provenance, hashes and angle limitations in [the manifest](inputs/manifest.json). Existing source code remains under `reference/pilot/`; reusable code under `base/`; scratch experiments and diagnostics are separate. This historical role implementation is not an artistic-likeness acceptance or a training dataset. Current research focuses on editable head and hair; full-body inputs are archived for later work.
