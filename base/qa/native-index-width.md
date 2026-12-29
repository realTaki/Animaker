# Exact native index width (optional)

For an original standalone GLB that already satisfies the narrow [native palette schema](native-skin-palette.md), qualify actual unsigned scalar triangle-index values, ownership and binary layout before changing storage precision. Use the smallest exact standard integer width without its reserved maximum value. Distinguish storage from the topology budget.

```python
from pathlib import Path
from native_index_width import compact_native_index_width, write_native_index_width

candidate, receipt = compact_native_index_width(Path("source.glb").read_bytes())
# Alternatively create a new private destination exclusively; no overwrite.
receipt = write_native_index_width("source.glb", "narrow-index.glb")
```

The source guard is unchanged. Only a dedicated tight UInt32 element array in a known triangle primitive, with maximum value at most 65,534 and correct actual bounds, can be narrowed. It may not alias another owner or accessor semantic. All original accessor and bufferView IDs, unused original accessors, images, untouched view bytes, ordered numeric indices and native attributes/rig/morph/clip metadata are preserved. Known four-byte alignment may be rewritten; unknown references/extensions, overlapping/unexplained gaps, malformed or ambiguous values and no qualified stream stop the operation. The output's independent dense parser checks numeric order plus every other stored view and semantic descriptor. The pure API returns a separate byte string and scalar receipt; the optional exclusive file writer avoids assembling an extra contiguous output before writing.

[Q9/e51 actual evidence](../../researches/Q9/e51/experiment.ipynb) selected 6 Pilot and 1 Willow streams, 823,068 and 55,092 actual ordered index elements. The 16-bit streams halved their logical element bytes; full-file saving 7.122% and .631%, respectively. The [actual fresh implementation parity](../../references/native-storage/replay.md) creates the exact two historical B hashes, 14 native posed P/I statements and 28 ordinary stock frame payloads exact. This proves identical deterministic physical-predicate inputs, not a separate strict-intersection computation. The unchanged official strict validator still returns invalid on both sources and candidates (9 Pilot / 35 Willow errors). No geometry simplification, universal GLB compatibility, actual GPU performance or total runtime memory claim. Invoke explicitly; the normal exporter/viewer is unchanged.

Use the separate [sparse morph helper](native-sparse-morph.md) for dedicated Float32 targets. The input contract of this helper remains dense and deliberately does not silently accept the sparse output.
