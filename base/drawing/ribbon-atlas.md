# Indexed ribbon texture charts

`ribbonAtlas(faces, column, rootHint, options)` creates an independent
Float32 UV array for pre-indexed, disconnected rectangular strip charts.
The provided per-vertex intrinsic `column` value identifies each
longitudinal chain. A finite `rootHint` distinguishes its two ends;
the larger endpoint value is the root. Each non-flat connected
component must be a rectangular strip, with exactly two triangles
covering every adjacent cell, either diagonal and a consistent winding
allowed. Unused vertices, ambiguous chains, folded/duplicate/incomplete
cells and insufficient atlas extent fail. A caller-declared flat
component instead samples one padded swatch and does not need to unwrap.

The returned `tiles` describe actual vertex IDs, triangle IDs,
content origin and resolution in a shelf-packed square atlas, with
`padding` texel gutters and texel-center coordinates. No existing
position, UV, index, morph, normal or skin attribute is edited by
this function. The caller owns authored intrinsic values, resolution,
swatch classifications, separate UV-set binding, image painting,
gutters/filtering, glTF validation and ordinary-loader appearance.
Use rectangular strip charts and flat swatches. A welded periodic tube needs
an explicit UV seam first; validate topology separately.

Run `npm run check:ribbon-atlas` for neutral synthetic exact-cover,
packing and rejection tests. The original Pilot integration uses this
same algorithm to generate the UVs of 76 islands (51 non-flat,
55,456 triangles); an independent replay matched its complete returned
UV bytes. Its role-specific materials, rendered texture and format
packager stay in the role.

Verify portable pigment with standard GLTFLoader on the exact export:
correct baseColor UV set, rest and posed motion, front/oblique/side/back
under a second light. Record custom-shader and standard appearance separately.
