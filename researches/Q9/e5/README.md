# Q9/e5 — Native animation export/re-import

Open the single current [experiment.ipynb](experiment.ipynb) for the actual matched legacy 4.3.2 and supported 5.2.6 LTS results. Source, fixed analysis and two version-specific measurements are retained together.

The external input is the original actual Animake Pilot R194 GLB (SHA256 `e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775`). Raw model/vertex payloads are not bundled. The immutable native control appends only a test animation of the original existing blink/jaw targets. Actual source and exported files have exact hashes in both result receipts.

The [EL4CTEO/blender-skills source](https://github.com/EL4CTEO/blender-skills/tree/d26a1324ab74b5e1b952b1f7d5e776231d3aae8e) (MIT) must be available at that exact commit. The supported [official Blender 5.2 LTS distribution](https://download.blender.org/release/Blender5.2/) 5.2.6 Linux x64 archive SHA256 is `cb46b4a3f2cb033e4a1813d024ca5b184bd8738194e5aca8e6d313cd8a4cde4e`. Use the explicitly selected portable binary. The legacy replay uses the actual historical Blender 4.3.2 executable accessible as `blender`. Node needs the project's existing Three.js r179 and esbuild; Python needs NumPy, SciPy, Pillow; compile the small diagnostic raster using g++. Exact Python scientific environment is in the legacy result.

```bash
bash replay-modern.sh /path/R194.glb /path/pinned/blender-skills /path/project/node_modules /path/blender-5.2.6-linux-x64/blender /empty/modern-output
# Historical reproduction only:
bash replay.sh /path/R194.glb /path/pinned/blender-skills /path/project/node_modules /empty/legacy-output
```

The replay generates fresh candidate binaries and measurements outside this report. The old import instability is addressed only by selecting a compatible interpreter hash order before any import, not by modifying geometry. The official 5.2.6 importer no longer uses the unordered set path. Both stored results use exactly the same trajectory evaluator. CPU indexed diffuse/embedded-albedo and clay figures show actual source and export; the Node GLTFLoader independently checks geometry/AnimationMixer (texture placeholders, not a renderer). The unused browser capture scripts record the originally intended stock render; Cloud's browser executable was missing. Both actual versions reject this export route as an asset-preserving production replacement despite successful file/presence checks.

Protocol and replay source hashes are frozen. Candidate freeze manifests mention external private binaries and raw logs as provenance; package manifest verifies all included source-safe artifacts.
