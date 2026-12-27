# Animaker / Pilot

Build the Pilot reference character with Three.js; Clay is optional.

```sh
npm ci
npm test
npm run build
```

Open **`dist/anime-pilot.html`** directly. The default is the editable head and physical eyes and lids, with the web renderer’s anime materials. Drag to turn the model. Choose **Ungroomed head** to inspect the same face without hair. To get the same geometry as a portable asset, run `npm run export:cage` and load `dist/anime-pilot-quad.glb` in any glTF viewer. Its standard materials differ from the browser’s anime renderer.

- **What changed compared with the earlier drawing?** The geometry selector switches between the physical and legacy drawing modes. Open `?legacy=1` to start in the earlier mode.
- **Measurement cameras:** `?plate=1&cage=1` keeps the fixed orthographic camera on the physical character. `?plate=1` alone preserves the historical drawing baseline. The *Bare sculpt* style is a legacy surface study, not the physical ungroomed-head toggle.
- **Optional browser smoke:** With Python Playwright, Pillow and Chromium installed, run `python tools/qa/check-preview-entry.py dist/anime-pilot.html`; use `--chromium PATH --software` on a CPU-only machine.

See [the Pilot character layout](reference/pilot/README.md), [migration notes](MIGRATION.md) and the shared workflow on main. Andrew DiZenzo’s MIT license is retained.

For portable hair color and the offline rebake recipe, see [Hair paint in a standard glTF viewer](docs/portable-strand-pigment.md).
