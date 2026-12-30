# License and provenance

## Software

This repository's code is released under the [MIT License](../LICENSE), retaining Andrew DiZenzo's upstream [anime-pilot](https://github.com/andrewtdiz/anime-pilot) notice and crediting Taki Wang's Animake contributions.

## Assets and references

Raw third-party game binaries (`.fbx` meshes, game textures, and material files) are kept outside Git so the repository stays lightweight and clean. Tracked files consist of original code, aggregate measurements, metadata manifests, and separately generated reference sheets.

| Study | Source summary |
|---|---|
| [Pilot](../tasks/pilot/inputs/manifest.json) | Upstream [anime-pilot MIT software](https://github.com/andrewtdiz/anime-pilot/blob/acd77b1dc71295ae664a1c0c40779b85bf34cda2/LICENSE) and separately sourced assets. Eight original author concept/normal references in `prompt/character/` are [explicitly excluded from the MIT grant](https://github.com/andrewtdiz/anime-pilot/blob/acd77b1dc71295ae664a1c0c40779b85bf34cda2/README.md#L67-L69) and retained as private study inputs; generated multi-view/turntable references have separate provenance. Redistribution of those original pictures needs separate authority. |
| [Manju](../tasks/manju/inputs/manifest.json) | Creator reference clips/stills, generated design/multi-view sheets, and Gemini turnaround videos. |
| [Willow](../tasks/willow/inputs/manifest.json) | Source still from [@nbykos](https://x.com/nbykos/status/2133852341086699979), generated multi-view/design sheets, and Gemini turnaround videos. |
| [HJT benchmarks](../references/hjt/README.md) | Known-geometry study metadata and AI-generated reference sheets referencing [HJT Studio](https://hjtstudio.com/); raw game archives are loaded locally during experiments. |

## Optional third-party software and parameter data

The [Face Lab adapter](../base/model/face-lab/README.md) contains pinned toyxyz MIT engine code and attributed project-original CC BY 4.0 parameter data/priors. Its retained notices and [source lock](../base/model/face-lab/upstream-lock.json) describe all changes, including omission of embedded indexed preset-lash geometry with unclear per-array lineage. The procedural-only adapter includes no example model, third-party artwork, viewer or original external source mesh. Preserve the attribution and change notice if sharing outputs incorporating the licensed material.
