# License and provenance

## Software

[MIT](../LICENSE), including Andrew DiZenzo's [anime-pilot upstream license](https://github.com/andrewtdiz/anime-pilot/blob/acd77b1dc71295ae664a1c0c40779b85bf34cda2/LICENSE) and Taki Wang's original Animaker software contributions. Preserve upstream and dependency notices. Third-party code, model weights and assets retain their own terms. A Creative Commons license for independently owned artwork or data would be a separate grant.

## Reference assets

| Study | Provenance and publication scope |
|---|---|
| [Pilot](../scratch/pilot/inputs/manifest.json) | Concept/normal images and several textures from the pinned MIT upstream repository; separate AI-generated views and Gemini turntables. Retain upstream attribution and verify separately sourced asset rights. |
| [Manju](../scratch/manju/inputs/manifest.json) | Creator-published videos and extracted stills are private source references. The project-generated design sheets are distinct fan illustrations. For public source references, use the recorded links and credits; establish redistribution rights before including original files. |
| [Willow](../scratch/willow/inputs/manifest.json) | [@nbykos Kling AI film](https://x.com/nbykos/status/2133852341086699979) is historical design inspiration only; the source still is optional provenance. Separately generated views and Gemini turntable are modeling inputs. The [Kling user policy](https://kling.ai/docs/user-policy) requires prior authorization for use of its Service/output to develop, test or train other AI/ML systems, relevant to future Q8 work. |
| [HJT game-model research](../references/hjt/README.md) | [Publisher ownership](https://hjtstudio.com/sources); original game geometry, texture/material data, extracted coordinates/normals and true source-view pixels stay private. Repository evidence consists of aggregate research measurements, original algorithms/charts and separately AI-generated fan illustrations. Evaluate fanwork rights under the applicable policy, such as the [Genshin Impact secondary-creation guideline](https://www.hoyolab.com/article/1372702/). |

Input manifests record source, attribution, hashes, generator and known transformations. Generated fan illustrations and reconstructed meshes have distinct provenance from copied original assets. Source availability and noncommercial intent alone do not establish redistribution or training rights.

## Release and reproducibility

The reusable core runs `npm test` without character or reference assets. A complete private checkout additionally runs `npm run check:role-inputs` and `npm run test:roles`. Public releases select rights-cleared content with its notices and source links, independently test that scoped checkout, and review reachable Git history and GitHub metadata/logs. The private research archive retains original inputs and reproducibility evidence; removing current files alone does not remove historical copies.
