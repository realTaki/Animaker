# Native duplicate inverse-bind storage (optional)

Prefer an explicit lossless offline export copy when the original authoring skin and joint domains must stay separate, but exactly identical complete inverse-bind matrices are repeated on disk. This is narrower than the [native skin palette repacker](native-skin-palette.md): it preserves every original skin object and local joint palette, all original accessors and native IDs.

```python
from pathlib import Path
from native_ibm_dedup import compact_native_ibm_dedup, write_native_ibm_dedup

candidate, receipt = compact_native_ibm_dedup(Path("source.glb").read_bytes())
# Or create a separate private output exclusively, without overwriting anything.
receipt = write_native_ibm_dedup("source.glb", "shared-ibm.glb")
```

The optional CLI is `python base/qa/native_ibm_dedup.py source.glb shared-ibm.glb`.

The existing dense native parser is unchanged. Qualify at least two original skin objects in one **exact complete common domain**: identical ordered global joints, explicit same skeleton root, separately owned original dedicated tight Float32 MAT4 inverse-bind accessors/views, identical descriptors except original view ID/offset, exact full matrix raw bytes; unsupported, aliased, already-shared, orphan, ambiguous, nonstandard or differing bind domains stop. No arbitrary grouping, sparse inputs, bone remap or semantic guess. The first actual original IBM view becomes the canonical payload; each original IBM accessor keeps its own identity and references that same raw storage. Repack only known four-byte-aligned views and known bufferView references, preserving every other original view including unused accessors and image bytes. Independently decode every original raw accessor, compare every original view (including the removed duplicate views via the shared payload), prove the only new alias is the declared IBM accessor set, and compare all original metadata except required reference/layout updates. Preserve original source bytes. Keep this storage transformation independent of [index width](native-index-width.md) and [sparse morph](native-sparse-morph.md) options; arbitrary compositions are not qualified.

[Q9/e68](../../researches/Q9/e68/experiment.ipynb) actual Pilot and Willow 7 and 215 skin objects remain separate; file reduction 61,448B (.265794%) and 2,723,456B (15.570193%) respectively. The [actual new implementation replay](../../references/native-ibm-dedup/replay.md) reproduces both historical B files byte-exact, all14 direct native P/I poses, 28 ordinary stock captures, and 1,106/42,570 actual original ordered joint/IBM associations exact. Original standard loader matrix capacities remain70,784/2,724,480 bytes; strict validator still invalid with unchanged9/35 errors and25/73 warnings. No native memory/GPU throughput, topology/rig reduction, generic consumer, original clearance or art acceptance claim.

Keep the authoritative editable original. Original accessor IDs in the compact file are still separate but their shared binary payload is an alias. Any later raw inverse-bind edit must copy-on-write first (or edit the original dense source), rather than assuming original independent storage per skin. No default exporter/viewer/role changes.
