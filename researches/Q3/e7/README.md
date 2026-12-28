# Q3/e7 — Editable hair cards: CHARM and HairDeck

Open the single executed [experiment notebook](experiment.ipynb) for the question, actual source-render comparisons, results, and reproducible commands.

The CPU stage uses true original geometry as an oracle for the sampled sections. It tests the representation, not image/point-cloud inference. The independently reproduced archived data show a relative benefit from HairDeck's root-width orientation and rotation-minimizing frames, while all four B locks still miss the absolute useful-geometry gate (0/4). The official CHARM mesh extractor produced no usable template for the seven real components. The separately proposed pretrained point-cloud stage is pending GPU access and is not included in these results. The complete independent CPU replay reproduced all 218 candidate arrays, 72 held lock/arm/camera measurement rows, seven extractor statuses, all scientific aggregate fields and both rendered JPEGs exactly; [receipt](independent-replay.json).

The original driver, configuration, protocol and timestamp are byte-identical; the portable preregistration manifest changes four local input path prefixes only. The original preregistration digest is `7a6e7b5d1dc09329bf5eea41f705b2057dae709feda227042b48d64f7a3e4444`. The stored aggregate references that original digest, not the portable path mapping.

## External source and exact replay

CPU dependency versions actually used: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Pillow 13.0.0, trimesh 4.6.11, networkx 3.4.2. Use the repository's common environment where compatible; add trimesh/networkx/scikit-learn to an isolated environment. DejaVu fonts are used for the diagnostic JPEG. No neural checkpoints or GPU required for this stage.

```sh
python fetch_external.py --external "$EXTERNAL"
python verify_inputs.py --external "$EXTERNAL" --barbara "$BARBARA" --lumine "$LUMINE" --qa "$QA"
python benchmark.py fit --external "$EXTERNAL" --barbara "$BARBARA" --lumine "$LUMINE" --qa "$QA" --out "$NEW_RUN"
python benchmark.py evaluate --external "$EXTERNAL" --barbara "$BARBARA" --lumine "$LUMINE" --qa "$QA" --out "$NEW_RUN"
python report.py --external "$EXTERNAL" --barbara "$BARBARA" --lumine "$LUMINE" --qa "$QA" --run "$NEW_RUN" --census "$PRIVATE_CENSUS" --out "$NEW_REPORT"
```

Use absolute paths for external data, authorized source arrays, the repository's strict QA module directory, and new empty output destinations. Verify input SHA-256 against `prereg.sha256`: `BARBARA` is an object-list JSON with Body/Face `name,P,I` and a sibling `private-component-receipt.json` (Body/groups[0]/components/triangle_indices); `LUMINE` is an object-list JSON with Body/Face `name,vertices,triangles` and Body `triMaterial` (hair material 0). Both use the actual source global coordinate convention converted by the exact driver. The independent census driver also expects Fischl in Barbara's schema and Keqing/Ayaka with a hair-material object `name,V,F`:

```sh
python inventory.py --barbara "$BARBARA" --lumine "$LUMINE" --fischl "$FISCHL" --keqing "$KEQING" --ayaka "$AYAKA" --out "$PRIVATE_CENSUS"
```

These privately accessed HJT source inputs and derived control-point arrays are not distributed. The original source arrays, original external files and QA module must be available to reproduce exactly; later source versions or differing numeric/library environments can change results. Fit and held evaluation are separate commands with a candidate hash check. A replay uses the original whole geometry oracle with fixed camera roster and private outputs. The six cameras were not used in fitting, but the underlying true geometry was. Preserve the historical freeze rather than overwriting it.

Upstream sources: [CHARM](https://github.com/hyz317/CHARM) (GPL-3.0) and [HairDeck](https://github.com/hyz317/HairDeck) (Apache-2.0). The public test data are downloaded from the [official HairDeck release](https://huggingface.co/hyz317/HairDeck/tree/129ad77fba42edfb79a59246f43b11d3fc64c6d1). Upstream code and third-party data are external dependencies, not vendored. The official original test directions are reference controls, not the original artists' polygon meshes. The ordinary illustrated source renders are evidence of this technical study.
