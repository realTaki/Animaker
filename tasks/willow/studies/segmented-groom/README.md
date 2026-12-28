# Willow G21 layered groom study

The current role study develops the complete flowing hair composition from the Willow reference turntable. Twenty-five independently shaped closed clumps (17,712 triangles) form the crown, fringe, side and rear layers. The latest combined preview uses the exact current 00f8 head, with the body and artistic finish still in progress.

## Shape the nape and side corridor

Compare front, profile and rear source frames together. Let the shoulder locks turn toward the back below the neck, and introduce lower transition leaves where the source calls for coverage. Attach each leaf to its actual parent lock at the lower transition rather than repeating the upper route. This preserves the clearer upper layering while filling the side corridor.

In the actual fixed-head comparison, G19's duplicated upper path raised intersections to 887; G20 reduced them to 368. G21 retains the G18 count of 88 hair/hair and 18 local self-crossing pairs, with zero hair/head and new nape/outer-layer crossings. Inspect the individual tips and remaining overlaps during the next art pass.

| Current actual measure | G18 | G21 |
|---|---:|---:|
| Side source coverage, +90° | 80.11% | 89.98% |
| Side source coverage, −90° | 85.21% | 95.87% |
| Lower rear silhouette IoU | .8205 | .8338 |
| Closed clumps | 23 | 25 |

The side masks use the same source-plane support for source and model after correcting a prior unequal cutoff. Both profiles retain the visible near iris. These AI reference frames provide approximate directions and silhouettes; hair length and pose vary across frames. The controlled comparison uses the earlier FB7 head. The latest site preview instead uses the independently checked 00f8 head with zero measured strict contacts across its 15 parts and all 25 hair clumps.

## Reproduce the current build

The [input receipt](inputs-receipt.json) pins the registered source video, the earlier exact physical FB7 head and the strict geometry gate. With the repository's Node dependencies and Python environment, run the source-only build in a fresh output directory:

```sh
python tasks/willow/studies/segmented-groom/replay.py \
  --head-mesh /path/to/continuous-face-features-mesh.json \
  --head-glb /path/to/continuous-ear-portable.glb \
  --out /path/to/new-groom-output
```

The independent replay reproduced all 12 source crops, the G21 control JSON, geometry GLB and fixed-pigment GLB byte for byte. It generates the physical audit and standard export alongside the editable source. The [replay receipt](evidence/owner-replay-receipt.json), [side coverage](evidence/G18-G19-G21-side-corridor-receipt.json), [geometry audit](evidence/geometry-audit-G21.json), [visible crossings](evidence/visible-crossing-G21-aggregate.json), [head attachment check](evidence/head-current-00f8-attachment-contact.json) and [actual capture receipt](evidence/stock-capture-G21-receipt.json) detail the measured result. Run the included measurement and viewer scripts with the corresponding actual captures for fuller visual inspection.

The earlier G17/G18 builder, evidence and comparison source remain available in the [G18 checkpoint](https://github.com/realTaki/animake/tree/85942fc353253991212253b08758c6f223ea2e3f/tasks/willow/studies/segmented-groom). The current builder creates G21 directly. The production task entry remains the established complete-role export.
