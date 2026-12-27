# Stage prompt templates

Reusable briefs for delegating specific stages to an AI agent or image generator. Replace bracketed inputs with your asset details and adapt tooling as needed.

## 1 · Design image -> multiview keyframes -> optional turnaround

> Given [design image(s)], preserve [identity, proportions/style, distinctive features]. Generate a matched multiview reference sheet with front, ±45°, both profiles (±90°), both rear three-quarters (±135°), and back views using consistent lens, framing, scale, neutral pose, soft even lighting, and a clean contrasting background. Isolate occluded parts where helpful (e.g., bald head vs. hair-on head; intact vs. open assembly). Mark inferred rear details clearly.

> (Optional video pass) Condition a slow, single-direction 360° turnaround video on the checked keyframes with fixed camera height, scale, pivot, pose, and lighting. If no video model is available, use the 8+ distinct keyframes plus close-ups.

## 2 · Audit and register references

> Inspect the generated views for mirrored/repeated angles, direction reversals, scale drift, and occluded features. Estimate shared scale, origin, and view angles across frames, flag low-confidence or conflicting panels, and reserve held-out angles for evaluation before fitting.

## 3 · Semantic topology and coarse base

> Plan low-poly edge flow on front, three-quarter, and profile views, marking openings (eye sockets, mouth), bends, and feature lines (brow, nose bridge, ear, jaw). Build an editable coarse cage with clean opening loops, verify proportions and wireframe in clay across views, and confirm whole-form silhouette before subdividing.

## 4 · Iterative sculpt / optimization round

> Adjust [target region] of the shared 3D surface; add local subdivision only where coarser topology cannot match the form. Render candidate and baseline under identical registered cameras, overlay reference outer silhouettes and visible interior features (eye rims, ear, lips, hair gaps) with a clear color legend, and report signed discrepancies (separating width error from center shift). Compare neutral clay separately from toon shading/ink.

## 5 · Assembly, articulation, and export

> Fit hair layers, optical parts, or removable accessories with clean roots and clearances; rig and test key motions (rest, half/full blink, jaw, smile, head turn). Export GLB, reload it in a standard viewer without custom shaders, and check held-out views, backface culling, UVs, weights, and collisions. Compare standard material vs. optional stylized shading separately.

## Targeted briefs

### Face & eye topology refinement

> Show the bare block, low-poly face with eye/mouth openings (optics hidden), and subdivided mesh under identical lighting. Verify lid and lip boundary loops, nose bridge, ear return, and jaw profile. Add optical parts, lashes, brows, and mouth interior separately; test neutral, half-blink, full-blink, jaw open, and smile with ink off and on for light leaks or skin clipping.

### Layered hair (or feathers / overlapping plates)

> Starting from the fitted bare head, build the scalp cap, inner underlayer, and outer fringe/side/rear locks with clear IDs and over/under ordering. Check root attachment, part gaps, twist continuity, tip convergence (single apex rather than degenerate zero-area rings), ear exposure, and nape spacing from front, profile, and rear views. Add highlights and ink last.

### Body, garments, and props

> Block trunk, limbs, hands, and feet with clean joint support loops; test key bends (elbow, knee, shoulder, finger curl/fist) before garment layering. Build garments over the accepted body with hem/cuff thickness and check clearances in raised-arm and crouch poses. For mechanical props, verify wall thickness, pivot alignment, and swept clearance across the full motion range.

### Lighting and delivery check

> Lock camera and pose while sweeping the key light, then lock the light while orbiting the camera to verify shadow stability and rim/outline behavior. Reload the exported GLB in an independent standard loader and report any differences between custom runtime shaders and portable glTF appearance.
