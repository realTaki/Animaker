# License and provenance

## Software

This repository's code is released under the [MIT License](../LICENSE), retaining Andrew DiZenzo's upstream [anime-pilot](https://github.com/andrewtdiz/anime-pilot) notice and crediting Taki Wang's Animaker contributions.

## Assets and references

Raw third-party game binaries (`.fbx` meshes, game textures, and material files) are kept outside Git so the repository stays lightweight and clean. Tracked files consist of original code, aggregate measurements, metadata manifests, and separately generated reference sheets.

| Study | Source summary |
|---|---|
| [Pilot](../scratch/pilot/inputs/manifest.json) | Upstream MIT concept/normal sheets and textures from `anime-pilot`, plus separately generated multi-view and turntable references. |
| [Manju](../scratch/manju/inputs/manifest.json) | Creator reference clips/stills, generated design/multi-view sheets, and Gemini turnaround videos. |
| [Willow](../scratch/willow/inputs/manifest.json) | Source still from [@nbykos](https://x.com/nbykos/status/2133852341086699979), generated multi-view/design sheets, and Gemini turnaround videos. |
| [HJT benchmarks](../references/hjt/README.md) | Known-geometry study metadata and AI-generated reference sheets referencing [HJT Studio](https://hjtstudio.com/); raw game archives are loaded locally during experiments. |
