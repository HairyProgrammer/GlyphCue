# Source history

The four modules in GlyphCue v0.1.0 were extracted from three files in the
archived TopoDiff code supplement. The dates below are modification times
recorded in the ZIP entries. No time zone was stored. These values describe
the archived files only. They do not establish a submission date, a public
release date or priority.

| Archived file | Recorded modification time | Current implementation |
| --- | --- | --- |
| `model/tcb.py` | 2026-06-14 19:23:02 | [Hint prediction](glyphcue/hint.py) |
| `model/topodiff.py` | 2026-06-25 22:49:26 | [Alignment and TCB](glyphcue/tcb.py), [ASM](glyphcue/asm.py), [BTI](glyphcue/bti.py) |
| `data/build_rtt_tokens.py` | 2026-06-25 23:02:20 | [RTT construction](glyphcue/rtt.py) |

## Changes for the public version

- The RTT builder accepts one grayscale array in memory and an explicit
  integer seed. The earlier script read files and derived seeds from paths.
  The public API validates the array, handles blank inputs and returns only
  tokens and a mask. Graph construction, the 17 fields and node-first
  truncation follow the archived implementation. Repeated graph eigenvalues
  can produce different bases across numerical libraries.
- The hint predictor, canonicalizer and modulation blocks were separated
  from the rest of the model. The public modules use package-relative
  imports. When a cue is absent, TCB and BTI now report zeroed diagnostics
  for the skipped computation instead of retaining values from a prior call.
  The example supplies synthetic features at both resolutions.
- The example, tests and documentation were written for this release.
  [Checksums](SHA256SUMS) cover the released source and documentation.
  The private archive and its metadata remain separate.

## Experimental scope

The TopoDiff technical appendix described local skeleton-node offsets and a
separate protocol for global geometric perturbations. Neither augmentation
pipeline is included here. The translated fork in the example is a simple
interface check. The 300-pair cross-instance evaluation belongs to the later
GlyphCue work.
