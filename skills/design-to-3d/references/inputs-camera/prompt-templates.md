# Stage prompt templates

Reusable briefs for delegating specific stages to an AI agent or image generator. Replace bracketed inputs with your asset details and adapt tooling as needed.

## 1 · Design image -> multiview keyframes -> optional turnaround

> Given [design image(s)], preserve [identity, proportions/style, distinctive features]. Generate a matched multiview reference sheet with front, ±45°, both profiles (±90°), both rear three-quarters (±135°), and back views using consistent lens, framing, scale, neutral pose, soft even lighting, and a clean contrasting background. Isolate occluded parts where helpful (e.g., bald head vs. hair-on head; intact vs. open assembly). Mark inferred rear details clearly.

> (Optional video pass) Condition a slow, single-direction 360° turnaround video on the checked keyframes with fixed camera height, scale, pivot, pose, and lighting. If no video model is available, use the 8+ distinct keyframes plus close-ups.

## 2 · Audit and register references

> Inspect the generated views for mirrored/repeated angles, direction reversals, scale drift, and occluded features. Estimate shared scale, origin, and view angles across frames, flag low-confidence or conflicting panels, and before fitting reserve whole held-out angle ranges with guard frames for evaluation.

## 3 · Semantic topology and coarse base

> Plan low-poly edge flow on front, three-quarter, and profile views, marking openings (eye sockets, mouth), bends, and feature lines (brow, nose bridge, ear, jaw). Build an editable coarse cage with clean opening loops, verify proportions and wireframe in clay across views, and settle the overall silhouette in the [whole-form visual review](../qa-export-tools/checkpoints.md#4-whole-form-visual-review) before subdividing.

## 4 · Iterative sculpt / optimization round

> Adjust [target region] of the shared 3D surface; add local subdivision where the coarser topology needs more resolution to match the form. Render candidate and baseline under identical registered cameras, overlay reference outer silhouettes and visible interior features (eye rims, ear, lips, hair gaps) with a clear color legend, and report signed discrepancies (separating width error from center shift). Compare neutral clay separately from toon shading/ink.

## 5 · Assembly, articulation, and export

> Fit hair layers, optical parts, or removable accessories with clean roots and clearances; rig and test key motions (rest, half/full blink, jaw, smile, head turn). Export GLB, reload it in a standard viewer with custom shaders off, and check held-out views, backface culling, UVs, weights, and collisions. Compare standard material vs. optional stylized shading separately.

Before expensive painting or dynamics on a full character, preview the assembled static mesh plus material groups and a short articulation sequence. Use a shared head/neck/body rest assembly and separate the intended semantic parts for editing.

## Targeted briefs

### Component appearance revision

> With [accepted mesh and design], identify the target faces, material and UV space. Show the original unlit color, clay/edge guide and design crop at the same camera. Propose a bounded, aligned local color or surface edit; transfer approved visible pixels using registered depth and facing, protect original pixels outside the selected mask, and inspect UV density, coverage, seam endpoints and saved texture binding. Compare neutral clay, unlit base color and simple toon in the same views. For animation, test the correction on the posed surface, not just a camera orbit.

### Study a process clip

> Review [process video] end to end. Note the extraction method, sampled ranges, and enlarged transition frames. At [frame/time], separate visible geometry from captions and hypotheses, and identify wipes, disappearing grid patches, camera changes, and occluded roots or contacts. Turn each uncertain claim into a test you can run on your own object. See the [Cube to Sorin study](../research/cube-to-sorin.md) for a worked example.

### Face & eye topology refinement

> Show the bare block, low-poly face with eye/mouth openings (optics hidden), and subdivided mesh under identical lighting. Verify lid and lip boundary loops, nose bridge, ear return, and jaw profile. Add optical parts, lashes, brows, and mouth interior separately; test neutral, half-blink, full-blink, jaw open, and smile with ink off and on for light leaks or skin clipping.

### Layered hair (or feathers / overlapping plates)

> Starting from the fitted bare head and matching source views, sketch the part and flowing fringe, side and rear masses. Try the [editable piece workflow](../hair/layered-locks.md#hair-and-layered-strips): a small composition of broad cubic-Bézier or traced-rail pieces, each with width, thickness, thin crescent/leaf section, stable transport, tapered tip and clear layer order. Use a concealed liner for any genuine coverage gaps. Review the actual white/clay mesh and section profiles across front, profile, oblique and rear views, then evaluate texture, broad highlights and shadow separately. For a closed single-tip [tapered lock](../../../../base/neutral-study/tapered-lock.md), budget `2 × positive stations × section edges` exported triangles and check the actual GLB. Let the design and quality checks choose the piece count and density.

### Registered geometry guidance images (optional input)

> Derive each map from the same supplied RGB view, preserving exact pose, crop, camera, silhouette, and visible semantic boundaries. Return a separate clean **normal** image: camera-space unit surface directions encoded RGB from −1 to +1, red toward screen-right, green toward screen-up, blue toward the viewer, uniform background; represent physical surface orientation rather than painted color, line art, highlights or shadow.

> Return a separate registered **relative-depth** image of that same view: grayscale, nearer surfaces brighter and farther surfaces darker, valid visible object distinct from the uniform background. Preserve depth discontinuities and occlusions between face, lids and optical parts. Keep the prompt's convention and each original output in the task input manifest. Use a calibrated range only when the actual source provides one; reserve the original RGB image and physical anchors for scale and layer alignment.

Use the [task guidance-map contract](../../../../tasks/README.md#registered-guidance-maps) and [Q2/e12](../../../../researches/Q2/e12/README.md) to evaluate actual reliability and combining cues.

### Body, garments, and props

> Block trunk, limbs, hands, and feet with clean joint support loops and continuous shared neck/body interfaces; test key bends (elbow, knee, shoulder, finger curl/fist) before detailed garment layering. Build garments over the accepted body with hem/cuff thickness and check clearances in raised-arm and crouch poses. For mechanical props, verify wall thickness, pivot alignment, and swept clearance across the full motion range.

### Object with a moving cover

> Preserve [mount planes, opening dimensions, pivot axis, and clearance]. Show the aperture and wall in section with the cover removed, and compare base, lid, and hardware alone and assembled. Sweep through [range] in both directions. Report the minimum gap, angle, and part IDs at closest approach, plus any intended stop contact. Verify the same pivot and visible inner contour after an independent reload. For a static item, use support and thickness checks instead.

### Lighting and delivery check

> Lock camera and pose while sweeping the key light, then lock the light while orbiting the camera to verify shadow stability and rim/outline behavior. Reload the exported GLB in an independent standard loader and report any differences between custom runtime shaders and portable glTF appearance.
