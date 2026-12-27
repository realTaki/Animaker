# Rendered geometry receipt, version 1

For each **ordered** record encode the UTF-8 name length, flat XYZ scalar
count, and flat triangle-index scalar count as three little-endian uint32
values, followed by the name bytes, IEEE754 Float32 XYZ and little-endian
Uint32 triangle indices. Concatenate records and SHA-256 the complete bytes.
Names must be unique, nonempty and well formed; coordinates finite even after
Float32 conversion; actual indexed triangle arrays nonempty and in range.
Each record consumes at least 37 bytes (12-byte header, nonempty name, one XYZ and three index scalars); impossible count/byte metadata is rejected even when both receipts are identically invalid, and total bytes are bounded by Uint32. This is the protocol first verified by Manju's real rendered head/hair audit.

The JS and Python helpers take explicit flat position/index arrays, with
the same ordered names. They deliberately do not traverse a model or apply
a pose. A **neutral local** audit must serialize the actual drawn neutral
geometry attributes, not role parameters, an earlier mesh, or a separate
concept. For a **posed world** audit, the renderer and independent analyzer
must both supply the evaluated vertex positions and indices in the same
space, and capture the pose time, morph weights and camera independently.
Never use local-rest geometry identity as evidence of evaluated pose identity.

Perform the browser receipt on the same loaded mesh objects used for capture
immediately before rendering, compare protocol/meshCount/bytes/SHA with
independent audit geometry, and stop on disagreement **before** screenshots
or metrics. Both a positive real case and a deliberately wrong/a-priori
previous asset case are useful tests. This receipt does not hash camera,
material/vertex color, UV/texture, transforms, animation, draw visibility,
or renderer shader behavior; record those separately. It proves identity of
the serialized geometry and order, not that a screenshot is itself correct
or that no additional geometry was rendered. Keep source media and private
full-size assets outside source control.

## Independent tested cases

- The original Manju R67 browser physical-head/hair audit (74 ordered records,
  1,400,619 bytes, SHA-256 `e902ee9309ac90a66f58fb4b39362bbdc477de27b1bf20dedcea8c2e1b1661c7`)
  is reproduced exactly by both language implementations against its actual
  private numeric audit data.
- An independent ordinary Willow R36b GLTFLoader browser imported the actual
  21 physical head/hair meshes, compared its live attributes against the
  independently decoded file, and matched 1,778,860 bytes with SHA-256
  `6ead33d18f05816289f976258f0f7abacfff5d7e58a3b4ba80a47e786c4a1bdc`.
  A real R35c earlier-geometry receipt had the *same* record count and byte
  length but SHA-256
  `481baf43e00c336a7accdbe3b93078457712502fdee653e92f3f109f93e61e96`.
  That wrong audit was rejected before any browser draw or negative PNG,
  followed by one actual positive WebGL draw. The fixture only renders the
  selected audited solids, not unaudited eyes/costume; this is a geometry
  provenance fixture, not a likeness or visual-product-quality result.

`npm run check:geometry-receipt` and the Python unit tests validate a fixed
cross-language known digest and malformed/incorrect input rejection.
For actual ordinary GLBs, the generic optional fixture:

```sh
python -B tools/qa/check-geometry-receipt-browser.py \
  CURRENT.glb DIFFERENT_PRIOR.glb ORDERED_NAMES.json PRIVATE_OUTPUT_DIR \
  --chromium /path/to/chromium
```

`ORDERED_NAMES.json` is a caller-supplied array of unique records
`{"name":"explicit exported raw node name","loadedName":"actual loader node name"}`.
The independent audit reads the raw node's triangle/POSITION accessors;
the browser reads the corresponding live loaded object's attributes. Use
only actual selected names, with no source images, role paths or GLBs in
the committed fixture. The output directory must be fresh: a previous HTML, PNG or receipt causes an early rejection, preserving prior evidence and preventing a failed re-run from appearing successful. The fixture expects both assets to have the specified
nodes, but different geometry for its negative case. It requires Playwright
and local software/hardware WebGL-capable Chromium; it is not a remote service.
