# Topology and deformation

## Authoring cage first

- Start from a neutral symmetrical facial structure when the design supports it; keep asymmetric ornaments and fringe separate. Mark brow, inner/outer canthus, upper/lower lid, nose base/tip, lip corners, chin, ear root and jaw hinge. Use visible volume from both profiles and three-quarters, not an extrusion of the frontal portrait.
- Build eye apertures and surrounding closed edge loops, with stable inner and outer corner vertices. Run multiple rings from lid rim through the socket and brow/cheek transition; converge away from the bending lid. Seat the globe inside a real socket and connect the deforming lids to the surrounding face. Preserve the sclera wedge and iris silhouette in profile; the eye should gradually occlude in the rear quarter through depth, not pop, turn transparent, or be painted over. A globe in front of an unbroken closed skin surface is an assembly workaround, not socket topology.
- If speech or mouth opening is required, build a mouth slit, connected upper/lower rims and an interior or capped inner wall. Keep continuous loops around the lips, through corners into the cheek, and down the jaw; test asymmetric corner motion and jaw rotation. A surface stroke is fine for optional ink, not evidence of a movable mouth. The *edge flow* transfers between styles; the thickness of lips, projection of the nose and depth of the eye sockets must follow this character.
- Prefer quads aligned with deformation on the authoring cage. Route necessary poles away from lip corners, eyelid folds and the facial silhouette. Triangulated exports are normal: keep a deterministic correspondence from the cage to generated triangles, seams, weights and morphs. Vertex count alone says nothing about correspondence. A drawn grid does not demonstrate connectivity, valence, openings, manifold boundaries or the ability to animate.
- Sculpt in stages: edit low-frequency volumes (forehead, cheeks, occiput, jaw), then local feature support under the eyelid or lip. Add a local ring/subdivision only when a fixed coarse cage cannot represent the required bend. *Optional* constrained edge-slide/relax can redistribute spacing along the surface; pin landmarks, seams, openings and crease/corner vertices. Check for foldovers, symmetry breakage, changed silhouette and deformation before/after. Do not globally smooth away a deliberately stylized cheek or pointed chin.

## Counterexamples that must fail review

| Claim | Falsification check |
|---|---|
| “We added socket loops.” | Hide the eye and hair; inspect the naked mesh, named loops, shared boundary indices and a cross-section. A closed skin sheet depressed in Z or a disconnected lid patch is not a welded lid ring. |
| “The new skull fits better.” | Hold camera, rig rest pose, projection, scale, outline pass and source registration fixed **across both assets**. Score fresh real captures in held-out angular intervals, separating width from centre drift and visible cheek from collar/neck. Compare silhouettes, not just predicted cage points. |
| “The eye problem is fixed.” | Test front, both sides, posterior transition, in-between angles and half-blink. Hide hair; compare depth/part IDs and the ink/material pass separately. A white sliver recolored skin, loss of the far iris, or broken mirrored winding fails. |
| “This exports.” | Load the exact GLB in an independent viewer without the project runtime; articulate the jaw, blink and turn the head while the camera stays still. Verify topology, normals/material side, UV/weights, animation and optional render-layer dependencies. |

When source drawings contradict one another, choose one stationary 3D structure, record the trade-off, and add only narrowly scoped, explicitly optional view-dependent ink. Never correct each source frame independently merely to improve overlap.

