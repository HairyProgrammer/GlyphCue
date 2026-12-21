"""Follow a single, synthetic fork through both GlyphCue conditioning paths."""

import numpy as np
import torch

from glyphcue.asm import AlignedStructureModulation
from glyphcue.bti import BottleneckTopologyInteraction
from glyphcue.rtt import build_rtt
from glyphcue.tcb import TopologyConditionedCanonicalizationBlock


def synthetic_pair() -> tuple[np.ndarray, np.ndarray]:
    """Draw a fork, then translate it and remove part of its stem."""
    ref = np.ones((128, 128), dtype=np.float32)
    step = np.arange(1, 37)
    ref[58 - step, 62 - step] = 0
    ref[58 - step, 62 + step] = 0
    ref[58:110, 62] = 0
    damaged = np.roll(ref, shift=(5, 8), axis=(0, 1))
    damaged[74:85, :] = 1
    return ref, damaged


@torch.inference_mode()
def main() -> None:
    torch.manual_seed(7)
    gray, damaged = synthetic_pair()
    tokens, mask = build_rtt(gray, seed=7)
    if not mask.any() or tokens[~mask].count_nonzero():
        raise RuntimeError("Unexpected token mask or padding")

    # Both paths start from the same reference.
    ref = torch.from_numpy(gray)[None, None]
    image = torch.from_numpy(damaged)[None, None].repeat(1, 3, 1, 1)
    tcb = TopologyConditionedCanonicalizationBlock().eval()
    condition = tcb.build_tcb_condition(image, ref, tokens[None], mask[None])

    # Shallow features use the aligned two-channel map.
    structure = condition["aligned_struct_map"]
    shallow = torch.randn(1, 8, 128, 128)
    asm = AlignedStructureModulation(struct_channels=2, feat_channels=8).eval()
    local = asm(shallow, structure)

    # The bottleneck reads the original sparse tokens through masked attention.
    deep = torch.randn(1, 16, 8, 8)
    time = torch.randn(1, 32)
    bti = BottleneckTopologyInteraction(q_ch=16, time_ch=32).eval()
    raw, valid = condition["rtt_condition"]
    global_features = bti(deep, time, raw, valid)
    bypass = bti(deep, time, raw, torch.zeros_like(valid))
    torch.testing.assert_close(bypass, deep, rtol=0, atol=0)

    print("GlyphCue | synthetic CPU example | randomly initialized modules")
    print(f"RTT   {tuple(tokens.shape)}   {mask.sum().item()} valid tokens")
    for name, value, shape in (
        ("TCB", structure, (1, 2, 128, 128)),
        ("ASM", local, shallow.shape),
        ("BTI", global_features, deep.shape),
    ):
        if value.shape != shape or not torch.isfinite(value).all():
            raise RuntimeError(f"{name} produced an invalid feature map")
        print(f"{name}   {tuple(value.shape)}")
    print("Passed shape, finiteness, padding and empty-mask checks.")


if __name__ == "__main__":
    main()
