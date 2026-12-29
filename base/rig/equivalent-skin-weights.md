# Qualified native equivalent-transform class sums

When a real native mesh exceeds the target's four influence slots, qualify explicit equivalent joint classes from the actual skin matrices before considering a lossy reduction. Compute each row-major non-singular affine skin matrix as joint world × original inverse bind, over the intended native sampled motion roster. Supply the representative of each joint and every positive joint in rows requiring reduction. Representatives must be valid, idempotent indices; every required matrix pair must agree within 1e−6 (or a stricter declared tolerance). This is a sampled conditional qualification, not a proof about arbitrary or continuous animation, independent auxiliary motion, novel binds or arbitrary rigs.

In `base/rig/equivalent_skin_weights.py`:

- `qualify_equivalence(matrices, representatives, positive_support)` returns a frozen aggregate receipt (array shape states × joints × 4 × 4).
- `sum_equivalent_weights(joints, weights, matrices, representatives, positive_support)` actually rechecks that matrix roster, then accepts aligned unsigned J and stored Float32 W with 4 or 8 slots. For rows with more than four actual positive slots it normalizes/accumulates in Float64, sums every positive slot by the explicitly qualified representative, sorts weight descending then joint ID ascending, rounds to native Float32, and zero-pads. The first four slots of protected rows stay byte-identical; those rows must already have no positive second-set slots. Extra remaining classes, invalid native support or invalid input cause an explicit error. Requalify after changing the bind/motion.

```sh
python -B base/qa/test_equivalent_skin_weights.py
```

The function neither infers hierarchy nor drops weights to force a top-four result. It is a pure native-row operator: a compatible exporter must separately keep other arrays, rig, morph channels, topology and source-relative motion/contact intact.

### Actual replay evidence

[Q9/e38](../../researches/Q9/e38/experiment.ipynb) used six actual native Sick CC0 body/garment parts with a fixed real rotation-only diagnostic mapped from Pilot. A lossy strongest-four comparator and B explicit qualified summation were evaluated on the same full-eight source. The shared function exactly reproduces 907 affected rows (Skirt 84; Cloth 823), 4,203 unaffected rows in those owners, and the original B GLB bytes. Actual 26 support joints across 432 keys + 428 adjacent midpoints + 20 original diagnostic states (880 sampled states) have max absolute matrix difference 5.116813e−7. Over 32 held states and 5 controls the actual full8/B strict identities replay exactly, with 18,203 source/B held and 20,553 combined source/B pair occurrences, no novel IDs, and held RMS .000027775 mm; all protected world geometry is byte-identical. The original strongest-four comparator A had RMS .650218 mm and 866 new source-relative occurrences. This is conditional source compatibility, not generic motion or art acceptance, no file size claim.

[Actual implementation and physical replay receipt](../qa/native-skin-helper-evidence/equivalence-replay.json) and [optional replay entry](../../tools/qa/replay-native-skin-helpers.py). The genuine source/target models and native witness arrays remain in authorized local study custody. No role or default export behavior is activated.
