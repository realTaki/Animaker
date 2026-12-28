# Q2/e12 extension: local CPU depth estimator, real matched input

This is the same actual Lumine HJT source and exact two calibrated grayscale/normal source viewpoints as the earlier e12. The three mask and semantic-label observations are oracle inputs; the source 3D geometry is only available to the evaluator. The two original source RGB reference screenshots are independently acquired using the existing e9 source recipe. We do not distribute original game assets, source coordinates, depth arrays, or the model binary.

## Result

The specialized purpose-built predictor is **substantially better than asking an image generator to paint a depth map** on this single known identity under this registration and gauge. It is not a full-head reconstruction. Its joint normal+depth model does not pass the independent prespecified ≥10% improvement over the normal-only arm.

| Arm | Observed MAE (mm) | Four near-held common MAE (mm) | Near-held coverage |
|---|---:|---:|---:|
| N generated normal only | 11.7850 | 8.9031 | 93.19% |
| D ImageGen depth only | 40.2025 | 30.7629 | 90.25% |
| C ImageGen depth + normals | 40.0723 | 29.9178 | 90.39% |
| P Depth Anything V2 Small | 11.1486 | 8.3801 | 91.39% |
| J Depth Anything V2 + normals | 11.0818 | 8.3111 | 91.58% |

The common held intersection is now shared among all seven arms; this changes prior five-arm held mean values slightly, and does not imply those original fits changed. P passes all six depth-vs-ImageGen criteria; J passes only three of five joint-vs-normal criteria (fails both observed and held ≥10% gains). Normal-only N→J improvement is 5.97%/6.65% observed/held (rather than the declared 10%). P raw near-positive rank correlation is 0.93683 / 0.92482 versus D 0.24070 / 0.30941. An evaluation-only true-depth positive affine gauge gives P 7.85/7.45mm versus D21.95/19.27mm; it is never used by fitting. Board shows markedly better macro relief and materially less doubled frontal geometry than ImageGen, but averaged eye/nose, layered contours, neck attachment and unsupported rear remain inaccurate.

The two prior observed views and nine held angles are reused retrospectively, not fresh blind angles. This is one actual source identity and a pretrained estimator, not an empirical generalization claim, production editable mesh, metric-depth recovery, or human/agent quality comparison.

## Artifact and runtime

Lihe Yang et al., *Depth Anything V2*, NeurIPS 2024, arXiv:2406.09414 ([paper](https://arxiv.org/abs/2406.09414), [official upstream](https://github.com/DepthAnything/Depth-Anything-V2)). Only the 24.8M-parameter Small variant is explicitly Apache-2.0 upstream (larger models are not equivalent licensing). We used the distinct [ONNX Community fp32 export](https://huggingface.co/onnx-community/depth-anything-v2-small/blob/0d8d94ea44f483e26c9c33dad1a97c453ef9b80c/onnx/model.onnx), also Apache-2.0, exact SHA256 `afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c`, 99,060,839 bytes. [Pinned preprocessing config](https://huggingface.co/onnx-community/depth-anything-v2-small/blob/0d8d94ea44f483e26c9c33dad1a97c453ef9b80c/preprocessor_config.json) specifies 518 square bicubic resizing, ImageNet channel mean/std and 1/255 scale. This model outputs relative inverse depth; larger is nearer. It is treated as a local affine near-positive cue with the *same silhouette-only gauge* as prior e12, rather than reciprocally converting it into metric distance.

In the actual Linux x86_64 local run, ONNX Runtime 1.20.1 CPU provider, 2 threads, no network inference, session load took 1.514s; first model call 2.529s and second 1.949s, full per-image elapsed 2.739s and 2.061s, process peak RSS 407568 KiB (~398 MiB). Isolated runtime occupied 45 MiB, installed wheels totaled ~13.8 MB. No GPU, PyTorch, training, hosted services, or host environment change was required.

## Repeat the real experiment

First rerun the earlier e9 and e12 private source workflows with exact inputs. Use the e12 canonical result package's `run.py` for an exact private parent replay; e9's existing local source acquisition and rendering must supply the exact 640x640 frontal and +45-degree RGB screenshots with SHA256s recorded in `code/protocol.json`. The new model is invoked locally and never receives known geometry, true depth, oracle labels, or source masks. It receives the source RGB screenshots only. Its inference products are private.

Acquire the optional weight and isolated CPU runtime in a local temporary/research directory:

```sh
python -m pip install --no-deps --only-binary=:all: --no-cache-dir \
  --target /path/to/isolated-runtime -r requirements-cpu.txt
curl -fL -o /path/to/model.onnx \
  https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/0d8d94ea44f483e26c9c33dad1a97c453ef9b80c/onnx/model.onnx
printf 'afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c  /path/to/model.onnx\n' | sha256sum -c -
```

The exact historical source scripts and preregistration in code/ are retained unmodified. `replay.py` handles the official portable e12 parent receipt, because the original historical freeze SHA contains private absolute image paths and runtime. The wrapper checks the exact redacted canonical receipt SHA and all actual regenerated parent candidate files, and makes a narrow runtime-only receipt-check transform to copied source scripts (no numeric-method changes). The historical fit and evaluator retain exact original hashes. It independently compares actual aggregate replay results against existing measurements, allowing only small numerical CPU differences. It never requires serving private inputs online.

```sh
python replay.py --workdir /new/private/wd --parent-run /private/e12-run \
  --parent-receipt /canonical/Q2/e12/receipts/candidate-freeze-public.json \
  --e9-code /canonical/Q2/e9/code --runtime /path/to/isolated-runtime \
  --model /path/to/model.onnx --rgb /private/source-front.png /private/source-45.png \
  --source /private/source-PI.npz
```

The [current notebook](../experiment.ipynb) includes the extension readback and actual figure. Historical primary e12 negative remains unchanged and the extension is not a separate experiment ID.

## Owner clean portable replay

The source-only adapter was run against the actual original source inputs and canonical redacted parent receipt. Both inference NPZs and all four candidate NPZs reproduced byte-for-byte; every observed/held row, every aggregate statistic and all 11 frozen gates matched exactly, with zero difference in mean depth. The [owner replay receipt](receipts/owner-clean-replay.json) records the exact array digests and measured local CPU timing. The original source/receipt bytes and actual original reported runtime remain unchanged.

[Independent actual scientific QA](receipts/independent-qa.md) confirms all 77 rows by independent indexed z-max projection, zero numerical discrepancy.

## Current compatible security patch

The original frozen isolated replay used protobuf 5.29.5 (historical requirements SHA256 33ec051def0cbf35305c6caa4cf40ce4116b8c385aea517c7c3b9d8e5cc02feb, retained in Git history). The current optional CPU requirements use the first patched 5.29.6 for [GHSA-7gcm-g887-7qv7](https://github.com/advisories/GHSA-7gcm-g887-7qv7) / CVE-2026-0994. A clean actual Cloud CPU replay verified the official wheel and actual imported version, with the exact original model and source: both inference NPZs and all four candidate NPZs byte-identical; all 77 scientific measurement rows and all 11 frozen gates exactly unchanged. The [compatibility receipt](receipts/protobuf-5.29.6-compatibility.json) records the precise package/source/result identities. Use the patched current requirements for new replays.
