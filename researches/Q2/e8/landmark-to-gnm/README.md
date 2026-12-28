# Actual HRNet landmarks as input to the same GNM neutral base

The controlled comparison uses the same actual original two source views per role, the same official GNM neutral shape prior, first 170 identity controls, bounds ±3, ridge 3 px per coefficient, and up to 96 alternating iterations (C96). The prior exact frozen manual C96 output is re-forwarded as the matched baseline. Replace only the observed fit-view feature targets with actual HRNet predictions (the [previous 2D observation study](../anime-landmarks/README.md) uses the identical semantic map); run the same optimizer and camera-estimation procedure in each arm. Numeric cameras may differ because both arms estimate their own values. Score the previous historical held source with the same manual registration-only anchors and remaining manual feature targets, outside both arms' shape objectives. This is a paired shape-input test on already-known sources, not a new independent population or new GMR test.

| Actual role | Mean held MAE | Manual C96 | HRNet C96 | Manual / HRNet outer skin strict pairs |
|---|---:|---:|---:|---:|
| Pilot | 16.22 px | 13.34 px | 13.47 px | 183 / 120 |
| Manju | 19.78 px | 12.22 px | 12.48 px | 332 / 263 |
| Willow | 30.25 px | 16.22 px | 17.87 px | 262 / 174 |

Both fitted arms fail all three original absolute ≤7px held gates, with similar residuals. HRNet substitution reduces the counted exterior self-intersections relative to manual C96 but still creates new strict pairs versus that baseline; actual rendered folds and realistic anatomy remain visually inadequate. The comparison supports using the more accurate 2D feature proposals, but clearly separates them from selecting a plausible anime base and physically regular shape objective.

![Actual same-view GNM prior fit comparisons](evaluation/actual-hrnet-to-gnm-reader.png)

## Reproduce

Use the exact previous original lightweight GNM and prior sensitivity replay directories (the earlier C96 actual coefficient/geometry outputs; all private raw artifact hashes in the original freeze), and the original anime landmark source/model directory with the exact frozen front and oblique receipts from the previous entry. Copy only protocol.json and the three source scripts into a new external replay folder to avoid writing over recorded outputs. Regenerate the six fixed actual fit-view predictions, then freeze both matched fit outputs and evaluate the previous held rows. Supply the historical strict gate SHA4204fede… from the pinned original sensitivity entry; use the same pinned model, actual original source inputs, manual C96 artifacts and Python/runtime environments.

```sh
python extract_train.py --original "$ORIGINAL" --hrnet "$HRNET"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH="$ORIGINAL/upstream:$ORIGINAL/deps" python fit_compare.py fit --original "$ORIGINAL" --sensitivity "$SENSITIVITY" --strict-gate "$STRICT_GATE"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH="$ORIGINAL/upstream:$ORIGINAL/deps" python fit_compare.py evaluate --original "$ORIGINAL" --sensitivity "$SENSITIVITY" --strict-gate "$STRICT_GATE"
python make_reader_board.py
```

The exact [protocol](protocol.json), [joint pre-held freeze](freeze.json), [actual training receipt](fit/training-results.json), [actual evaluation](evaluation/result.json), [caption-only reader receipt](evaluation/reader-board-receipt.json) and [owner readback](owner-audit.json) preserve the measured experiment. Original fitted coefficients, geometry and private observation arrays remain in the external replay directory. The public reader board is a caption-only edit of the frozen ordinary clay comparison, with all noncaption decoded pixels exactly preserved.

Independent final raw re-forward reproduced all six official 17,821-vertex and sparse feature arrays byte-exact from their stored original coefficients; independent held projection means and maxima agree below 1e−10 pixels across the original 4/4/8 non-anchor point rows. Both original gates still fail; see the updated owner readback.
