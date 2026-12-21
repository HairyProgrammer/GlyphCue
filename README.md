# GlyphCue

**Structural guidance for ancient character restoration · v0.1.0**

How can a reference guide a damaged stroke when the two shapes do not line up?
GlyphCue uses aligned structure to guide local stroke placement and sparse
topology to represent how strokes connect. This repository contains four
conditioning modules and a CPU example built from a synthetic fork.

## Project history

An earlier version of GlyphCue was submitted to AAAI-27 under the title
*TopoDiff: Converting Compatible References into Structural Evidence for Ancient Character Restoration*.
The archived TopoDiff source files for RTT, TCB, ASM, and BTI carry June 2026
modification timestamps. The accompanying technical appendix described
skeleton-offset augmentation. GlyphCue later added a cross-instance evaluation
on 300 manually reviewed pairs.

See [Provenance](PROVENANCE.md) for the original file timestamps and the changes
made for this release.

## Run the example

Use Python 3.10 in a clean virtual environment. From the repository root, run

```shell
python -m pip install -r requirements.txt
python -m examples.synthetic
python -m unittest discover -s tests -v
```

The example draws three line segments in memory, shifts the drawing and removes
part of the stem. It runs on CPU without network access after installation.
The neural modules use random initialization. The output describes the flow of
features through the modules. It carries no claim about restoration quality.

The expected output on Python 3.10 with the listed dependencies is

```text
GlyphCue | synthetic CPU example | randomly initialized modules
RTT   (256, 17)   22 valid tokens
TCB   (1, 2, 128, 128)
ASM   (1, 8, 128, 128)
BTI   (1, 16, 8, 8)
Passed shape, finiteness, padding and empty-mask checks.
```

## How the modules fit together

| Module | Input and operation | Output in the example |
| --- | --- | --- |
| [Reference Topology Tokens (RTT)](glyphcue/rtt.py) | Trace a skeleton graph and encode its landmarks, edge samples and graph positions. | A 256 × 17 tensor with a Boolean validity mask |
| [Topology-Conditioned Canonicalization Block (TCB)](glyphcue/tcb.py) | Predict a [topology hint](glyphcue/hint.py) from the damaged image and RTT. Estimate scale and translation to align the reference. | A 128 × 128 map with soft foreground and neighborhood support channels |
| [Aligned Structure Modulation (ASM)](glyphcue/asm.py) | Apply bounded, spatially varying scale and bias to shallow features using the aligned map. | An 8 × 128 × 128 feature map |
| [Bottleneck Topology Interaction (BTI)](glyphcue/bti.py) | Attend to valid, unaligned RTT with a gated residual at the bottleneck. | A 16 × 8 × 8 feature map |

The two paths use the same reference. TCB passes the original tokens and mask
to BTI. Only ASM consumes the aligned structure map in this example.

### Token layout

`build_rtt(gray, seed=0, k=256)` takes a two-dimensional NumPy array with dark
strokes on a white background, scaled to [0, 1]. It returns CPU tensors with
shapes `[k, 17]` and `[k]`. A true mask value means a row is valid.

| Zero-based columns | Meaning |
| --- | --- |
| 0–1 | Node and edge-sample flags |
| 2–3 | Endpoint and junction flags |
| 4 | Node degree divided by eight |
| 5–6 | Relative x and y within the skeleton bounding box |
| 7–8 | Relative edge length and position along the edge |
| 9–16 | Eight graph Laplacian positional features |

## Scope

This is a partial source release. It omits the training pipeline, diffusion
backbone, sampler, model weights, datasets, pair lists and sample-derived
artifacts. The synthetic example checks interfaces and numerical behavior.
Reproducing the reported experiments requires additional resources outside
this repository.
