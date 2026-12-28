# Animake toolchain version manifest

**Observed 2026-12-28 UTC.** Maintenance snapshot, not an experiment. PHX (ARM64, Ubuntu 26.04.1) is the canonical build checkout; Dot Cloud (x86_64, Debian 13) hosts independent studies. Select a suitable tool and retain its exact version in each Q/e receipt. Current recommendations can evolve independently of historical pins.

| Tool | Actual PHX | Actual Dot Cloud | Current upstream and decision |
|---|---|---|---|
| Blender | Not installed in checked executable paths | Historic distro 4.3.2; one official portable **5.2.6 LTS** | [5.2 LTS](https://www.blender.org/releases/5-2/) supported through July 2028; [official 5.2.6 files](https://download.blender.org/release/Blender5.2/). Prefer supported 5.1+ for official MCP; keep 4.3.2 for historical replay. |
| Blender Lab MCP | Not installed | Modern host present; official MCP qualification ongoing | [Official Lab tool](https://www.blender.org/lab/mcp-server/) and [background command](https://projects.blender.org/lab/blender_mcp/src/branch/main/addon/blender_mcp_addon/__init__.py). [Q9/e8](../../researches/Q9/e8/README.md) evaluates persistent editing; [Q9/e5](../../researches/Q9/e5/README.md) actual native rig fidelity. Stock background and separately compiled headless builds are distinct. |
| Three.js / GLTFLoader | 0.179.1 exact lock | 0.179.1 in retained historic study tree | [r188 / 0.188.0](https://registry.npmjs.org/three/latest) current. Keep measured r179 contract; compare actual operator/GLB/role outputs before migration. [Q9/e1](../../researches/Q9/e1/experiment.ipynb) isolated newer LoftGeometry rejected in its local scope. |
| Three-Live CLI/MCP | **2.0.1** verified release, explicit local path | No confirmed CLI in PATH | [Latest v2.0.1](https://github.com/google/three-live/releases/tag/v2.0.1), source ca01ccb70c4928ca0947e303138f466b6c992e59. Use one binary; [Q9/e4](../../researches/Q9/e4/experiment.ipynb) supports repeated static projection, separate native appearance and motion. |
| Three BVH CSG / mesh BVH / esbuild | 0.0.19 / 0.10.1 / 0.28.2 | Same historic lock | [CSG](https://registry.npmjs.org/three-bvh-csg/latest), [BVH](https://registry.npmjs.org/three-mesh-bvh/latest), [esbuild](https://registry.npmjs.org/esbuild/latest): current. Retain lock. |
| Node / npm | 22.22.1 / 11.21.3 | 24.24.0 / 11.21.3 | [Lifecycle](https://nodejs.org/en/about/previous-releases), [release index](https://nodejs.org/dist/index.json): Node20 EOL 2026-04-30, Node22 latest22.24.0 supported to 2027-04-30; Node24 24.24.0 and Node26 26.15.1 LTS. Ongoing CI moves only Node20→22. [npm12.2.3](https://registry.npmjs.org/npm/latest) requires Node22 ≥22.22.2; PHX is one patch below this minimum. Retain npm11; prefer managed compatible Node patch before evaluating npm12. |
| Python / uv | 3.14.4 project venv / 0.13.15 | 3.12.16 / 0.13.15 | [Python releases](https://www.python.org/downloads/): 3.12.16 and 3.14.11 current on their series; 3.15.3 newest. CI keeps 3.12. PHX same-series managed patch is a maintenance candidate. |
| NumPy / SciPy | 2.3.5 / 1.17.0 | 2.3.5 / 1.17.0 | [NumPy 2.5.5](https://pypi.org/project/numpy/), [SciPy 1.18.1](https://pypi.org/project/scipy/) latest. Preserve scientific pins and compare actual numerical behavior before changing. |
| Pillow | 13.0.0 | 13.0.0 | [13.0.0 latest](https://pypi.org/project/Pillow/), four recorded moderate Dependabot manifests have no official fixed release. Continue upstream patch watch. |
| OpenCV | headless 4.11.0.86 | Default Python has no cv2; historical studies provided separate 4.11 runtime | [Headless 5.1.0.95](https://pypi.org/project/opencv-python-headless/) latest. Use pinned isolated 4.11 for measured workflows; 5.x compatibility separate. |
| Notebooks | nbformat 5.11.1 / nbclient 0.11.0 / ipykernel 7.4.0 / matplotlib 3.11.2 | First three absent from default Python; matplotlib 3.10.8 | [nbformat](https://pypi.org/project/nbformat/), [nbclient](https://pypi.org/project/nbclient/), [ipykernel](https://pypi.org/project/ipykernel/), [matplotlib](https://pypi.org/project/matplotlib/): PHX pins current. Execute the canonical notebook on PHX. |
| VTK | Absent in project env | 9.3.1 | [9.7.3 latest](https://pypi.org/project/vtk/). Keep historical Q2 workflow pin. |
| Inference / Python MCP | ORT, torch, JAX and MCP absent from project venv | Default no ORT/torch/JAX; exact Q2/e12 isolated ORT CPU 1.20.1, Q2/e8 isolated LiteRT 2.5.0, default MCP 1.29.0 | [ORT 1.32.0](https://pypi.org/project/onnxruntime/) / [MCP 2.4.1](https://pypi.org/project/mcp/) latest. Keep model/provider-specific study pins; official Blender MCP has its own compatibility contract. |
| Chromium / Playwright | Chromium 159.0.8154.112 snap verified in headless execution; Python Playwright absent | Playwright1.62.0, chromium launcher but actual executable absent | [Chrome stable 159.0.8154.112](https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions.json), [Playwright1.66.1](https://pypi.org/project/playwright/) latest. Prefer native static/Blender background and PHX ordinary GLTFLoader for color/rig milestones. Launcher presence alone does not mean a browser works. |
| FFmpeg / FFprobe | Not in PATH | 7.1.6 Debian | [9.1 upstream](https://ffmpeg.org/releases/) latest; keep actual video decoding receipts and use capable Cloud host rather than duplicate install. |
| glTF CLI | gltf-validator / gltf-transform absent | Neither confirmed in PATH | [Khronos validator](https://github.com/KhronosGroup/glTF-Validator), [glTF Transform 4.5.1](https://registry.npmjs.org/@gltf-transform%2fcli/latest). Existing ordinary loader, exact attribute and native motion/physical gates serve current workflow. |
| Git / gh | 2.53.0 / 2.108.0 | 2.56.1 / 2.46.0 | [gh 2.108.0](https://github.com/cli/cli/releases/tag/v2.108.0) current. Cloud historic tree 4b514a7 retains the correct canonical remote; PHX remains source authority. |
| CI Actions | setup-node v4, setup-python v5, checkout v4; current Node22/Python3.12 targets | Not a local Cloud dependency | [setup-node v7.2.0](https://github.com/actions/setup-node/releases/latest), [setup-python v7.1.0](https://github.com/actions/setup-python/releases/latest), [checkout v7.0.1](https://github.com/actions/checkout/releases/latest) current. Separate action-major/runner compatibility from the narrow Node lane change. |

The release values above were verified via official public package registries, upstream release metadata, or supported lifecycle pages. Reproducible versions remain at [package-lock.json](../../package-lock.json), [base QA requirements](../../base/qa/requirements.txt), [notebook requirements](../../researches/requirements-notebook.txt), and each optional study environment: [Q2 actual workflow](../../researches/Q2/actual-workflow/requirements.txt), [Q2/e8](../../researches/Q2/e8/requirements-minimal.txt), [Q2/e12](../../researches/Q2/e12/predictor-extension/requirements-cpu.txt), [Q3/e1](../../researches/Q3/e1/requirements.txt), [Q3/e3](../../researches/Q3/e3/requirements.txt).

## Actual portable executables

- **Blender 5.2.6 LTS**, official Linux x64 archive 384,196,244 B, SHA256 cb46b4a3f2cb033e4a1813d024ca5b184bd8738194e5aca8e6d313cd8a4cde4e; actual binary c5907a884f93fb077567b5fc68e6cc62d9fdc5f9e44641331c033ec17e986f17, build 7ff2de0bb2c1, installed ~1.238 GB (binary 174,314,752 B). Actual background startup exit 0, background=True, bundled Python 3.13.13. One shared portable x86 host; historical system binary retained.
- **Three-Live 2.0.1** actual PHX binary 15,528,648 B, SHA256 776889c27ea298201d4336179a9a66ac2ebb4cedee2e311b1b142858ee0823ed. Official CLI help runs; it has no --version switch, so release and digest identify it. Optional; no custom MCP.

Choose the verified local path explicitly:

```sh
export ANIMAKE_BLENDER=/path/to/verified/blender-5.2.6/blender
export ANIMAKE_THREE_LIVE=/path/to/verified/three-live-cli
python tools/toolchain/probe.py
"$ANIMAKE_BLENDER" --background --factory-startup --disable-autoexec --python-expr \
  'import bpy; print(bpy.app.version_string, bpy.app.background)'
```

The read-only [probe](probe.py) reports actual selected paths, runtime/version status, package availability and optional binary hashes. Use explicit historical executables and requirements for reproducibility.

## Actual corrective smoke and maintenance choice

A real wrong asset root silently produced a nonuniform default background in all eight Three-Live mask scenes despite an RPC success. The official text metadata correctly reported valid=false and ASSET_MISSING. The [native contour adapter](../qa/native-contour-batch.py) now checks the actual structured asset report and PNG content/dimensions before accepting output. The wrong root correctly fails with ASSET_MISSING; the correct root produces all eight original Q9/e4 mask PNGs byte-for-byte in 0.864 s with actual resolved asset IDs and triangle counts. [Exact maintenance smoke receipt](native-contour-smoke.json). This is a narrow correction for the measured integration failure.

Use native static contours, Blender background DCC and standard GLTFLoader materials/motion according to each actual task. The engineering priorities are the supported Node22 CI lane, the one supported modern Blender host and official MCP qualification, then isolated comparisons for major numerical/Three/runtime migrations. Keep measured locks and the Pillow upstream watch. Introduce a Q/e only for a substantive comparison, not for routine maintenance.

**Narrow security maintenance (2026-12-28):** Q2/e12 current isolated requirements now use protobuf 5.29.6 for GHSA-7gcm-g887-7qv7. The [actual compatibility replay](../../researches/Q2/e12/predictor-extension/receipts/protobuf-5.29.6-compatibility.json) reproduces all six model/candidate arrays and 77 metric rows exactly. Original experiment pins/results remain recorded as historical provenance.
