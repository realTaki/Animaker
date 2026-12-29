# Optional exact radius-bucket contact candidates

This separately callable NumPy/SciPy helper tightens only the conservative
broadphase used by the existing raw-index strict predicate. It does not change
geometry, source identity, collision semantics, or a default QA or export path.

## Contract

Use one explicitly qualified, already-posed original raw triangle index domain
in a consistent coordinate frame (native glTF metres in the measured studies).
Supply finite nonempty Float64 positions `P[N,3]`, nonempty original integer
`F[M,3]` with in-range indices, and a nonempty Boolean original face-selection
mask `selected[M]`. Selection restricts the initiating face, with potential
contacts tested against the complete supplied domain. Keep original indices
and positions rather than prewelding, renumbering, or rounding. An unsupported
dtype, empty selected region, invalid indices, all-zero triangle radius domain,
or unqualified numerical extent raises `ValueError`. A valid region with no
candidates has a zero-row result.

From the repository root:

```python
import sys
sys.path.insert(0, "base/qa")
from radius_bucket_contacts import (
    radius_bucket_candidates,
    radius_bucket_exact,
    radius_bucket_exact_with_receipt,
)

# P, F, selected are your already qualified original native arrays.
pairs = radius_bucket_candidates(P, F, selected)
strict = radius_bucket_exact(P, F, selected)
pairs, strict, enumeration = radius_bucket_exact_with_receipt(P, F, selected)
```

The first two methods return sorted unique pairs of original zero-based face
indices, `i < j`. The third returns both and untimed enumeration counts;
`radius_bucket_candidates_with_receipt` is useful when only candidate IDs and
the counts are needed. Inputs are unchanged. The five deterministic class
upper radii are `max_r * [1/16, 1/8, 1/4, 1/2, 1]`. Each nonempty class gets
a cKDTree and uses its actual maximum radius. The same original final
radius-sum and closed AABB filters, same shared **raw** vertex index exclusion,
and unchanged canonical bidirectional `penetrating` test are retained.
Returned identities are original IDs, not bucket-local indices.

The exactness target is the existing qualified Float64/raw-index computation,
not a broader physical intersection definition. Its shared raw-index neighbor
exclusion, tangent/coplanar omissions, and discrete posed-state scope remain.
For example, [Q9/e65](../../researches/Q9/e65/experiment.ipynb) independently
found a true interior crossing for a pair sharing only one physical vertex;
physical-lineage welding is a separate audit, not a safe exclusion
certificate. A zero here is not global mesh safety or continuous contact.

## Actual evidence and usage judgment

- [Q9/e64](../../researches/Q9/e64/experiment.ipynb): four actual native
  Willow/GirlA blocks, 371,627 conservative and 11,175 strict occurrences
  byte-identical. Original CPU 22.742 to 7.692 s, 2.956x. The original
  strict 5/6 reject remains because genuine new strict identities were
  absent across the sampled Willow poses.
- [Q9/e67](../../researches/Q9/e67/experiment.ipynb): eight actual separately
  authored CC0 Siroino PC/Mobile blocks, 83,384 conservative and 245 strict
  occurrences byte-identical including 20/17 unique source-specific novel
  pair IDs, respectively. Original strict 6/6 pass; aggregate CPU 20.217%
  lower, PC 23.54% faster, Mobile 0.49% slower.
- Fresh [implementation parity](../../references/radius-buckets/replay.md)
  checked all 12 original actual source blocks, complete conservative/strict
  arrays and source-novel identities against the independently called
  unchanged canonical predicate and original locked references. Twenty API
  guards are additional tests, not synthetic research. No research timing
  was repeated or re-scored.

Consider this optional helper for measured heterogeneous native domains and
verify original exact pair arrays and known novel source states; the smaller
Mobile workload did not demonstrate a speed benefit.
