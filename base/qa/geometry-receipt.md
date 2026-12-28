# Rendered geometry receipt, version 1

For each **ordered** record encode the UTF-8 name length, flat XYZ scalar
count, and flat triangle-index scalar count as three little-endian uint32
values, followed by the name bytes, IEEE754 Float32 XYZ and little-endian
Uint32 triangle indices. Concatenate records and SHA-256 the complete bytes.
Names must be unique, nonempty and well formed; coordinates finite even after
Float32 conversion; actual indexed triangle arrays nonempty and in range.
Each record consumes at least 37 bytes (12-byte header, nonempty name, one XYZ and three index scalars); impossible count/byte metadata is rejected even when both receipts are identically invalid, and total bytes are bounded by Uint32. This is the protocol first verified by Manju's real rendered head/hair audit.

The JS and Python helpers take explicit flat position/index arrays, with
the same ordered names. The caller supplies actual drawn arrays and evaluated coordinates. A **neutral local**
audit serializes the actual neutral geometry attributes. For a **posed world** audit, the renderer and independent analyzer
must both supply the evaluated vertex positions and indices in the same
space, and capture the pose time, morph weights and camera independently.
Compare evaluated positions for posed identity.

Perform the browser receipt on the same loaded mesh objects used for capture
immediately before rendering, compare protocol/meshCount/bytes/SHA with
independent audit geometry, and stop on disagreement **before** screenshots
or metrics. Both a positive real case and a deliberately wrong/a-priori
previous asset case are useful tests. This receipt does not hash camera,
material/vertex color, UV/texture, transforms, animation, draw visibility,
or renderer shader behavior; record those separately. The receipt verifies the serialized geometry and order; validate draw scope and
image output separately.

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
  The mismatched audit was rejected before drawing; a subsequent positive WebGL
  draw rendered the selected audited solids.

`npm run check:geometry-receipt` and the Python unit tests validate a fixed
cross-language known digest and malformed/incorrect input rejection.
## Optional final standard-viewer checks

After the routine native contour pass, a standard viewer is useful for independently checking actual exported geometry identity, materials and motion. For ordinary GLBs, the generic optional loader receipt fixture:

```sh
python -B tools/qa/check-geometry-receipt-browser.py \
  CURRENT.glb DIFFERENT_PRIOR.glb ORDERED_NAMES.json PRIVATE_OUTPUT_DIR \
  --chromium /path/to/chromium
```

`ORDERED_NAMES.json` is a caller-supplied array of unique records
`{"name":"explicit exported raw node name","loadedName":"actual loader node name"}`.
The independent audit reads the raw node's triangle/POSITION accessors;
the browser reads the corresponding live loaded object's attributes. Supply names from the actual selected asset; the shared fixture is asset-independent. The output directory must be fresh: a previous HTML, PNG or receipt causes an early rejection, preserving prior evidence and preventing a failed re-run from appearing successful. The fixture expects both assets to have the specified
nodes, but different geometry for its negative case. It requires Playwright
and local software/hardware WebGL-capable Chromium.


For a final WebGL material diagnostic, `tools/qa/check-shadow-material.py` compares actual shadow/material behavior (Playwright, Pillow and NumPy). The role-specific `tasks/pilot/tools/qa/check-current-pilot.py` checks actual loaded pose and expression changes. These viewer checks address separate output contracts; static camera contours use the lightweight native path described in [Q9/e4](../../researches/Q9/e4/experiment.ipynb).
