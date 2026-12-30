"""Integration test: real Llama generation with original VILA-U tokenizer.
Uses deliberately random toy weights; never reports model quality."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM
import bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path, default=bridge.ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for file in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
            shutil.copyfile(args.tokenizer_dir / file, tmp / file)
        config = LlamaConfig(vocab_size=32004, hidden_size=64, intermediate_size=128,
                             num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=2,
                             max_position_embeddings=256, bos_token_id=1, eos_token_id=2,
                             pad_token_id=0, tie_word_embeddings=False)
        LlamaForCausalLM(config).save_pretrained(tmp, safe_serialization=True)
        core = bridge.HFCore(tmp, "cpu", 256, "fp32", validate=False)
        assert core.tokenizer.convert_tokens_to_ids(list(bridge.VISUAL[:4])) == list(range(32000,32004))
        assert set(range(32000,32004)).issubset(core.ban)
        msgs = [{"role":"user","content":"A ball rolls down a slope. What happens next?"}]
        out = bridge.chat_once(core,msgs,8,0,0.9,123)
        assert 1 <= out["completion_tokens"] <= 8
        assert out["prompt_tokens"] > 0
        prompt = bridge.render(bridge.SYSTEM,[("user",msgs[0]["content"])])
        scores = [core.score(prompt,c) for c in ("It rolls.", "It floats.")]
        assert all(row["tokens"] > 0 and row["sum_logprob"] < 0 for row in scores)
        print(json.dumps({"test":"random tiny Llama integration only", "completion_tokens":out["completion_tokens"],
                          "prompt_tokens":out["prompt_tokens"], "score_count":len(scores),"passed":True},indent=2))


if __name__ == "__main__":
    main()
