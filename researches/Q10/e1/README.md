# Q10/e1 — Fixed skin pigment on an unchanged 3D head

Open [experiment.ipynb](experiment.ipynb) for the complete actual comparison, results, protocol chronology, engineering/visual scope, and replay instructions. The original shared implementation lives in the [Willow semantic face study](../../../tasks/willow/studies/semantic-face-patch/README.md). The historical source RGB experiment is exploratory (four appearance-fit views, two check-only views that were used earlier for geometry/camera). The 8-camera export-fidelity check was prospectively locked after the candidate was frozen and before fresh rendered pixels. It tests portability of one baked fixed appearance material, not dynamic light or recovery of unseen source geometry.

Actual authorized source and generated asset inputs are external during exact replay:

    python researches/Q10/e1/run.py --source-crops PRIVATE_HISTORICAL_REGISTERED_CROPS --out NEW_PRIVATE_OUTPUT

or reuse the exact original role replay output:

    python researches/Q10/e1/run.py --role-output EXACT_ROLE_OUTPUT --out NEW_PRIVATE_OUTPUT

This reproduces the frozen field receipt and actual portable standard GLB, then prepares two self-contained viewer pages. Optional --chromium /path/to/chromium --capture-dir PRIVATE_LOCAL_WRITABLE_DIRECTORY captures real ordinary stock browser screenshots, or capture the provided pages externally at 1680x1400 and 2240x1050 and run --evaluate-existing NEW_PRIVATE_OUTPUT. The historical role-input prep checks all six exact JPEG hashes; video-derived crops are a separate fresh observation, not an exact historical Q10 replay. No raw model/crop/pixel arrays in this repository. Composed analysis image is actual rendered source/model comparison only, not recoverable model data.

[source-lineage.json](source-lineage.json) records exact frozen source hashes, current output-root locator adaptation and original source commit. [lock-initial.json](lock-initial.json) is the actual before-render snapshot. [result.json](result.json) stores the actual aggregate receipts. The [independent fresh replay](independent-replay.json) reproduces both stock-browser captures, field and GLB, both scoring receipts and diagnostic boards: eight exact artifact hashes. The appearance assessment holds physical anatomy fixed, with separate future artistic and motion evaluation.
