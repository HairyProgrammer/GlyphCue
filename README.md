<h1 align="center">GlyphCue</h1>
<p align="center"><strong>Reference-guided restoration of ancient characters</strong></p>
<p align="center">
  <a href="glyphcue/rtt.py">RTT</a> &nbsp;·&nbsp;
  <a href="glyphcue/tcb.py">TCB</a> &nbsp;·&nbsp;
  <a href="glyphcue/asm.py">ASM</a> &nbsp;·&nbsp;
  <a href="glyphcue/bti.py">BTI</a> &nbsp;·&nbsp;
  <a href="examples/synthetic.py">CPU example</a>
</p>

![A synthetic reference, a shifted input with a gap, and the endpoints, junction and edge samples extracted from the reference](examples/structure.svg)

A reference can preserve the connections between strokes even when their positions differ.
GlyphCue uses this information at two scales.

- **Stroke placement.** [TCB](glyphcue/tcb.py) uses a [predicted hint](glyphcue/hint.py) to align the reference with the damaged input. [ASM](glyphcue/asm.py) uses the aligned strokes to modulate shallow features.
- **Connectivity.** [RTT](glyphcue/rtt.py) encodes endpoints, junctions and samples along each stroke. At the bottleneck, [BTI](glyphcue/bti.py) attends to these tokens in the original reference geometry.

## Run the example

With Python 3.10, run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m examples.synthetic
```

The [example](examples/synthetic.py) draws the fork above and extracts 22 tokens from its three branches. It uses randomly initialized modules to check both paths on CPU. Run the [tests](tests/test_modules.py) with `python -m unittest discover -s tests`.

This repository contains the four conditioning modules. The training pipeline, datasets, reference pairs and model weights are excluded.

## Project history

An earlier version was submitted to AAAI-27 as *TopoDiff: Converting Compatible References into Structural Evidence for Ancient Character Restoration*.
The archived source files for the four modules have June 2026 modification dates. The original technical appendix described skeleton-offset augmentation. The evaluation on 300 manually reviewed cross-instance pairs was added later in GlyphCue.
