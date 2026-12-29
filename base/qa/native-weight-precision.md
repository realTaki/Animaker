# Optional explicit native weight precision

Keep the original F32 native glTF editable source. For an explicitly
qualified standard runtime copy, this separately callable helper rounds the
original four Float32 `WEIGHTS_0` slots into an exact normalized unsigned
integer simplex. It changes actual W values (lossy); it is not lossless
storage, rig fitting, influence reduction, topology reduction, or a default
export rule.

## Choose an explicit precision

From the repository root, on an eligible original native GLB:

```sh
python -B base/qa/native_weight_precision.py source.glb output-u16.glb --bits 16
python -B base/qa/native_weight_precision.py source.glb output-u8.glb --bits 8
```

The file method exclusively creates a separate output; existing paths are
never overwritten. The in-memory method
`compact_native_weight_precision(source_bytes, bits)` returns output bytes
and a readback receipt. `quantize_weight_rows(W, bits)` exposes the same
source-qualified row operator for nonempty Float32 Nx4 arrays. Both APIs
require an explicit integer 8 or 16 and valid nonnegative finite source rows
with sums within 2e-7 of one. Inputs are unchanged.

Each positive original slot receives at least one integer unit, original zero
slots stay zero, no slot or joint is reordered, and each integer row sums to
65535 (U16) or 255 (U8). The squared distance to the normalized original
Float32 row is minimized by deterministic marginal allocation, with the
original slot order breaking ties; one-unit exchange optimality is checked.
Tiny positive weights can therefore increase. Read back decoded standard
normalized integers and evaluate the real native source-relative deformation,
normals, original physical contact identities and ordinary native consumer
appearance in the required poses. U16 is the more conservative first choice
in similarly qualified consumers.

## Qualified source and custody

The file repacker deliberately supports the actual Q9/e61 standard embedded
single-buffer, one-mesh/one-triangle-primitive/one-skin source layout. It
requires dedicated exclusive referenced native view payloads, a single
skinned owner, original VEC4 JOINTS_0/WEIGHTS_0, the observed four UV channels,
source-vertex ID with exact declared original duplicate P/J/W groups, known native implicit-zero sparse or dense POSITION/NORMAL
targets, standard LINEAR original TRS animation, and the known single normal
texture with KHR_texture_transform. Every original accessor and view must be
accounted for and all typed accessors must decode. Unexpected metadata/ref
domains, extra weight sets, aliases, unsupported layouts, malformed views,
invalid original weight rows and unsupported precision fail qualification
rather than silently altering the source. It is intentionally not a general
GLB parser, does not loosen the existing dense or sparse storage parsers, and
does not replace full format validation.

The output retains every original semantic descriptor except the selected W
component type and normalized flag plus required binary layout offsets/lengths,
all original JOINTS and nonweight typed accessor bits (including sparse morph
data), all non-W view bytes including material image, and original node/skin/
animation ownership. Native source files remain authoritative and unmodified.

## Actual source evidence

[Q9/e61](../../researches/Q9/e61/experiment.ipynb) on actual independently
authored CC0 Siroino PC/Mobile: U8 and U16 each passed 7/7 on the 14 fixed
native role/case states, 42 sampled direct and ordinary-native contexts
including F32 source. Actual peak world errors U8/U16 .269633/.000981 mm;
normal-angle maxima .158857/.000699 degrees; no new sampled original physical
strict pair or degenerate IDs for either precision. Original source contact
defects remain. Logical selected W-stream savings 75%/50%; full native file
savings PC 1.478%/.985%, Mobile .683%/.455%. The independent actual native
precision validation is specific to these source rigs and poses, not universal
shape fidelity, continuous safety, GPU throughput, total runtime cost or
production artistic acceptance.

Fresh [engineering replay](../../references/native-weight-precision/replay.md)
reproduces the four exact original candidate bytes, all 42 ordinary
native and direct P/N/strict readbacks and original loaded typed W and non-W
custody. Guard tests are separate from actual source evidence.
