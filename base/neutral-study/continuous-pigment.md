# Continuous fixed surface pigment

`clippedContinuousPigment(parent, options)` is a small geometry operation
for actual fixed opaque surface details (for example, a narrow stylized
highlight) on an already authored indexed triangle surface. It clips each
selected true parent triangle by three scalar brush fields, interpolates
parent normals and linear RGB, and offsets the resulting actual vertices
along that continuous normal. It returns a new indexed BufferGeometry
with Float32 POSITION/NORMAL/COLOR, or valid empty clipped brush `null`.
It does not change parent positions, indices, normal, UV or colors.

The caller supplies ordinary non-interleaved, non-normalized Float32
POSITION/NORMAL vec3, UV vec2, RGB vec3 in [0,1] (no alpha), and an ordinary
unsigned integer triangle index. The selected parent domain must be valid:
unique non-degenerate indexed triangles, compatible normals and a
consistent material. Hidden/inward surfaces of a thin closed shell must
be deliberately excluded as appropriate, not accidentally painted by the
same 2D coordinates. The existing parent topology remains the authority.

```js
import {clippedContinuousPigment} from './continuous-pigment.mjs';
// parent: actual validated indexed BufferGeometry, all four attributes
const detail = clippedContinuousPigment(parent, {
  fields: (x,y,z,u) => [y-0.3, 0.7-y, 1],
  faceFilter: angularU => angularU.every(u => u > .1 && u < .4),
  paint: [.4,.5,.6], // linear RGB, not sRGB bytes
  offset: .0015,
  taper: [.009,.009,.24],
  strength: .85,
  weldTolerance: 1e-7,
  minimumTriangleArea: 1e-12,
});
```

Both callbacks must be deterministic and pure. The optional faceFilter
returns a real boolean and at least one selected triangle is required.
Fields return three finite signed values. Malformed attributes, indices,
selected duplicate/degenerate triangles and unsafe clipping/welding are
rejected. An otherwise valid brush that clips everything returns null.
Both offset and weld tolerance are expressed in the same **local units**
as positions (metres for standard glTF; not necessarily metres for scaled
authoring meshes); minimumTriangleArea uses squared local units.
Quantized welding occurs only within the same actual source vertex/edge
or one source triangle, and requires compatible source positions/normals.
Different topology seams are not merged just because coordinates overlap.

The output is actual geometry, not alpha or a view-dependent shader. Choose
an appropriate opaque RGB material and attachment in the role. It has no
automatic UV unwrap, texture baking, skin weights, morph targets, cloth
simulation or cross-component/continuous-pose collision proof. It does
not resolve coplanar overlaps or repair global parent topology. Validate
surface-to-detail distance and strict crossings on actual output with
ordinary GLTFLoader, including a separately split triangle soup:
a shared-index self-intersection test alone may miss bad overlaps.

`npm run check:continuous-pigment` is role-free. It exercises multiple
actual noncoplanar parent triangles with shared normals/colors, independent
topological seams whose offset points coincide, legitimate empty brush
and malformed-input/provenance rejection cases. This operator was
independently checked on two separately authored real parent meshes as
well, including exact generated position/index/normal/color preservation
on hardened validation. Role-dependent field/color parameters and
private actual source assets remain outside this shared module.
