# Animake public research page

Static, bilingual progress journal. `data.json` is the one maintained public research manifest: update the evidence, conclusions, links and translated captions together. Reuse the existing pinned Node/Three installation (`npm ci` only when dependencies need to be installed). From the repository root, build and serve a disposable project-local preview:

    (
        set -eu
        mkdir -p dist/site
        preview="$(mktemp -d dist/site/preview.XXXXXX)"
        trap 'rm -rf -- "$preview"' EXIT
        node site/build-viewer.mjs "$preview/viewer.js"
        python3 site/stage.py "$preview/public" --viewer-bundle "$preview/viewer.js"
        python3 -m http.server 8000 --bind 127.0.0.1 --directory "$preview/public"
    )

Open http://127.0.0.1:8000. Press Ctrl+C to stop the server and clean only this preview directory.

The Pages workflow deploys exactly that allowlisted artifact. In addition to static UI and curated screenshot WebPs, the three explicitly selected, user-authorized authored full-role GLBs are staged directly from their canonical role paths by exact source hash, native mesh/triangle/skin/clip roster and self-contained-resource checks. The compiled viewer uses the pinned Three.js/GLTFLoader/OrbitControls with retained MIT notices and loads only after an explicit interaction. No other source meshes, separate textures, input videos, notebooks or raw measurements are staged. The hero and each actual full-view card select the same version; all alternative WIP, clay and reduction records remain linked through the tasks or experiments. See home-presentation-receipt.json for exact source/image identity and selection rationale. Research source links are ordinary GitHub links; their accessibility follows repository visibility. Each experiment keeps its short displayed summary and status, with a collapsed bilingual explanation of the question, comparison, criteria, and conclusion. Keep the evidence path equal to the card link; explain descriptive or planned work without inventing a numerical pass threshold or result. The stage validator checks complete bilingual details and source paths. Research figures are shown once under their matching experiment ID, with a compact thumbnail and a full-caption lightbox. The validator also requires unique figure IDs, an existing experiment, bilingual captions and an allowlisted image.

The featured December 29 full views and portraits are exact source-render crops of the three completed original role exports; capture provenance, crop boxes, asset hashes and native roster are recorded in `home-presentation-receipt.json`. They represent export and scoped playback checks, not artistic acceptance or arbitrary-motion validation. Existing fixed design-reference thumbnails and all research figures retain their original provenance. Only the three selected full-role GLBs are published; old role versions remain tracked and restricted reference inputs or external library models are not published.

Use the project-local preview above for local tests. Test both language choices, role front/oblique selection, result filters and figure lightbox on mobile and desktop. English is the default; the language choice is stored locally per visitor.
