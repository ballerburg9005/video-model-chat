"""CPU smoke for actual Diffusers Wan 3D DiT forward with random tiny weights.
Does NOT test pretrained Wan semantics, GPU memory, or full checkpoint loading.
"""
import json
from dataclasses import replace

import torch
from diffusers import WanTransformer3DModel
from wan_dit_chat import Settings, latent_experiment, summarize


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2,
                                 attention_head_dim=16, in_channels=4, out_channels=4,
                                 text_dim=32, freq_dim=16, ffn_dim=64, num_layers=2,
                                 rope_max_seq_len=64).eval()
    embeds = [torch.randn(1, 8, 32) for _ in range(4)]
    settings = replace(Settings(), height=64, width=64, frames=9, steps=3,
                       seeds=(7, 11), sigmas=(0.25, 0.75), guidance=2.0)
    shape = (1, 4, 3, 4, 4)
    a = latent_experiment(model, embeds, settings, shape=shape)
    b = latent_experiment(model, embeds[:2] + [embeds[3], embeds[2]], settings, shape=shape)
    same = max(abs(x - y) for rowa, rowb in zip(a, b) for x, y in zip(rowa, reversed(rowb)))
    assert same < 1e-6, (a, b)
    result = summarize(['first', 'second'], a, settings)
    print(json.dumps({'test': 'tiny random WanTransformer3DModel', 'candidate_order_max_error': same,
                      'shape': shape, 'probe_scores': a, 'result': result, 'status': 'PASS'}, indent=2))


if __name__ == '__main__':
    main()
