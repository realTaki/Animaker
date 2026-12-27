# Reusable character library
- **model**: implicit surfaces, polygon construction, seams, neutral jaw and strand curves.
- **rig**: template skeleton and a local-unit, camera-parent-independent head frame.
- **drawing**: typed face projection, mixed-angle lattice, eyelid construction/interpolation, outline, common paint codes and light model.
- **motion**: spring chains and a loop clock. Character poses, colliders and authored hair rest lengths belong to a character.
- **fit**: numerical registration, regularized cage fitting, eyelid fitting and structured validation. These tools consume measured point JSON, not source bitmaps at runtime.
- **web**: Three.js/CSG modeling host, texture catalogue and shader adapters.
The base must have no imports into `reference` or `scratch`. The common module graph builds on its own, without character texture aliases or Clay. Only character-specific adapters use legacy specifiers.

- garments: reusable skinned pattern construction and textile parameters.
- neutral-study: transitional object-space surface and swept hair-lock methods.
- qa: correspondence/attribute gate and asset-free regression fixtures.

- **hand**: parameterized implicit hand surface, wrist edge, mirrored winding and joint weight blending. Each role supplies palm/finger dimensions, bind and rest pose, finish and sheet coordinates.

- **body**: measured torso/arm/leg cross sections, neutral volume, garment rim/settle and blended upper-body skinning; role profiles own anatomical anchors, chest relief and proportions.

- **toon-program**: the original vertex-color material/shadow, paint and skinning pipeline, with typed tint palettes, role-supplied decoration, optional deformation and diagnostic hooks.
- **illustration**: role-independent soft cel fill and post-process pen contour; the role supplies its shadow tint.
- **contact-shade**: the original cloth/skin proximity bake with configurable radius, sampling, smoothing and portable no-Clay host.

- **explicit neutral-study surface**: Manju's real Catmull–Clark quad refinement, open boundaries and explicit position/topology separation, plus fixed anatomical-axis surface projection. Reused without changes by Willow's two genuine eye openings and optical seating. Neither API consumes a role or camera.
