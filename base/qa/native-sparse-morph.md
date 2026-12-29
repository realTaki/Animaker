# Exact native sparse morph storage (optional)

Before changing an authored shape function, measure how many actual dedicated dense Float32 target rows are represented by the exact implicit-zero value. Lossless sparse storage can preserve every target and coefficient while reducing serialized bytes. Start from the unchanged [qualified dense native GLB contract](native-skin-palette.md), not an arbitrary sparse document.

```python
from pathlib import Path
from native_sparse_morph import compact_native_sparse_morph, SparseResultReader

result, receipt = compact_native_sparse_morph(Path("source.glb").read_bytes())
# Inspect the narrowly qualified generated result (separate from source parser).
raw_target = SparseResultReader(result).array(receipt["convertedTargets"][0]["accessor"])
with Path("sparse-result.glb").open("xb") as destination:
    destination.write(result)
```

The optional CLI is `python base/qa/native_sparse_morph.py source.glb sparse-result.glb`. Use an authorized local original and a new destination.

Only actual POSITION/NORMAL target semantics are qualified. Keep TANGENT and any accessor with mixed supported/unsupported target semantics dense. The selected accessor must be Float32 VEC3, dedicated and tightly packed, with no non-morph use. The selected view must be owned only by that accessor. The low-risk selection rule saves at least 256 actual logical payload bytes after index alignment. A row is present when *any* of its original IEEE bits are nonzero. This retains negative signed zero, subnormals and small values rather than applying a tolerance; a truly all-positive-zero array needs no invalid zero-count sparse object. Use the smallest legal unsigned sparse index type for the original count, strictly increasing source indices, exact values, and known four-byte alignment. Preserve the identity of all original accessors and every nonselected view including unused data; update only the known bufferView references and storage metadata. The separate narrow reader decodes implicit-zero outputs and validates actual ranges; it is not a general sparse GLB validator, does not support dense-plus-sparse overlays, and does not weaken any original dense importer or palette checks. Compare every raw typed accessor bit and unchanged semantic/view data to the qualified original as an explicit round-trip gate.

[Q9/e41 actual evidence](../../researches/Q9/e41/experiment.ipynb) used the native Pilot and Willow sources. Selected payload bytes decreased 92.71% and 83.78%; whole-file bytes decreased .863% and 5.76%. The [fresh implementation replay](../../references/native-storage/replay.md) reproduces both original B exactly, all 2,577 / 3,601 original accessor hashes, all 56 / 94 actual morph rows, 23 CPU posed P/I/N states and 92 paired ordinary/normal stock frames. The stock Three.js loader still expands the same decoded typed morph bytes. Sparse storage is not active geometry/shape simplification, artist acceptance, decoded/GPU memory savings, arbitrary sparse support or exporter activation. Check actual native motion, normal and ordinary renders after explicit repack.

The separate [native index width](native-index-width.md) helper uses the same unchanged dense input schema. Sequential composition on sparse output is not currently qualified.
