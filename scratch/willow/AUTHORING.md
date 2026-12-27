# Willow: authoritative editable role head

The accepted R46b model is the existing visual/rig baseline:
repository source `b135bd75ae94df09fc4b307f7f3d202e2ce81ce4`, ordinary
GLB `d930176e28ffb34fb78e628639938a0ff1d427bd4bb19ab6347f75052de478c4`
(17,386,704 bytes). The representation migration does not alter its visual
or physical geometry. The sole production head/face assembly is
`profile/head-authoring-r46b.json` (SHA-256
`e544b85dbf0c3ef1f88b831c5efa64932aa8e87d19d6fd0c103626b7c47d7967`).
It uses the same `animaker-editable-role-head-v1` schema and shared numeric
and bounded-cage identity helpers as the other roles. It contains only
original editable numeric geometry, material/transform records and
actual facial endpoints, not a generated GLB or any private film/texture
reference. The production `model/authored-head.ts` reads this record.
The historical `model/head.ts` procedural face is retained as an offline
numerical provenance/reference generator; its separate old explicit
hair-binding reference remains in use for the unchanged groom. Normal
head assembly and head lab do not generate a replacement full face.

## Edit the authored identity, not an unrelated regenerated object

- The prebind role is Y-up, +Z forward, metre units. Its actual low
  sculpted cage contains 810 vertices, 755 polygons and deterministic
  persistent low labels, after the previously accepted jaw/eye low
  sculpt deltas. The high surface uses two Catmull–Clark levels:
  12,362 actual vertices / 24,384 rendered triangles. Exact high
  polygon/triangle order and generated semantic labels are verified
  against the immutable low identity. `high.positionPartId` references
  the one authoritative actual high position array within the real head
  part instead of duplicating it.
- There are 30 original physical head/ear/eye/mouth/ink parts with
  permanent assembly slot IDs. Each carries its actual typed attributes,
  indices, material, transform and groups. `controls` gives neutral,
  Joy, Blink, ClosedSmile and CalmGaze; `morphOrder` and explicit sparse
  endpoint attributes preserve each part's actual authored absolute
  targets in order. Only Joy and Blink have existing true authored
  low endpoints. ClosedSmile and CalmGaze were high-only physical
  controls; do not fabricate corresponding low controls. The existing
  ordinary pose mixer and role rig still carry the four expressions.
  Unsupported authored coordinate, identity, or index shape rejects.
- Both levels' explicit coordinate values remain numeric in the same
  record. JSON `-0` is written literally where an existing true low
  scalar had that bit, preserving signed zero within the same numeric array. Numeric attributes
  use canonical typed little-endian records and sparse exact endpoints.
  The actual relative deltas in the final GLB are produced by the
  unchanged exporter and verified against the prior actual export;
  a rounded endpoint may lose precision needed to recover an
  arbitrary previously stored relative delta.
- For future small interior low edits, use the common stable
  `bindCageEditIdentity` and `propagateSmallCageEdit` with source identity
  established before candidate creation. Preserve the high-detail residual
  rather than re-smoothing it away. The separate Willow geometric rehearsal
  on the accepted actual 810→12,362 ordered topology moved one low cheek
  control 0.5 mm, touching 169 actual high points/392 triangles, preserving
  344 genuine eye/mouth/neck boundary slots; full 24,384 triangle strict
  self intersection remained zero. That is a small geometric proof, not
  an adopted art change. Any real facial sculpt must independently update
  applicable anchors, physical eye/mouth fits, normals, morphology and
  inspect complete actual standard exports and source-contour overlays.

## Reproduce the representation migration and test it

```bash
npm run test:authoring
npm test
npm run build
npm run export:glb
npm run head:lab         # actual low wire uses the sculpted authored cage
```

The offline `scratch/willow/tools/willow/freeze-authored-head.ts` builds the historical
accepted head solely as a provenance check. Bundle it with esbuild for
Node (same role dependency graph as regular tools), and execute with a
**separate** fresh output JSON path and the verified prior ordinary GLB.
It rejects any other prior asset hash. Production consumes the frozen authored record; use the offline tool only for explicit migration or provenance checks.

The actual prebind comparison passes 30 parts / 162 typed arrays /
643,744 scalars, including 68 actual raw absolute morph attributes,
all indices/materials/part order/transforms, and the actual low neutral
and Joy/Blink endpoints. The normal full role is then built with the
same exact old skeleton, skin binding, hair, cloth and standard exporter.
The resulting ordinary GLB is byte-identical (same SHA above). Independent
ordinary standard GLTFLoader re-evaluated ten articulated pose payloads
(all 31 unaffected real head/body/hair/cloth arrays in each) and five
expression payloads exactly; fifteen portrait images (five actual
expressions × three angles) and three moving full-body/cape images are
PNG-byte-identical under the same ordinary standard GLB material.
The earlier collision reports apply to identical actual physical arrays.
The role's existing `ear-art-motion.ts` can repeat pose receipts using the
previous accepted dense hair-pose evidence. Actual renders/references
and binary artifacts remain outside source Git. This migration does not
claim an image likeness improvement or whole-character collision freedom.
