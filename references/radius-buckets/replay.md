# Exact native radius-bucket replay

The original Q9/e64 and Q9/e67 author studies are preserved with their original
source scope, scientific gate decisions, metrics and manifests. This separate
engineering replay validates the optional extracted native Float64/raw-index
operator against both original studies. The original source algorithm and
canonical raw strict predicate SHA-256 are recorded in [actual-replay.json](actual-replay.json).
No performance retiming, scientific re-scoring, source or geometry modification.

Provide the original authorized private e64 and e67 experiment directories
containing their original exact manifest, source lock, native posed input arrays
and frozen exact canonical references. Those raw inputs, original native
geometry, private face-pair identities and source arrays remain in their
authorized custody; none are required for ordinary unit tests or shipped here.
The adapter fails on a source/hash discrepancy before claiming parity.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python -B tools/qa/replay-radius-buckets.py --repo . \
    --e64 "$AUTHORIZED_E64_DIR" --e67 "$AUTHORIZED_E67_DIR" \
    --output "$NEW_REPLAY_OUTPUT_DIR"
python -B -m unittest discover -s base/qa -p test_radius_bucket_contacts.py
```

Provide a new output directory, rather than overwriting evidence. The adapter
runs one fresh canonical and one optional same-predicate calculation per actual
original block, preserving exact sorted raw face IDs, checks complete arrays
against the original postcanonical references and e67 prequalified actual
source references, and checks historical novelty and raw enumeration counts.
Only aggregate counts and SHA-256 identities are written.

The actual fresh run matched all four plus eight blocks, 455,011 conservative
and 11,420 strict occurrences. Actual e64 Willow sampled novelty stays zero
(original 5/6 reject), e67 PC20/Mobile17 source-specific unique novel IDs
match (original 6/6). The original workload-specific timings remain historical
evidence, not measured again here. The source-safe
[execution receipt](execution.json) records the guard suite, exact first
receipt hash and a reporting-only label correction with no computation change.
