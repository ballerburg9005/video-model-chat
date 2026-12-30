import json
import struct
import tempfile
import threading
import urllib.request
import urllib.error
import unittest
from pathlib import Path
from unittest.mock import patch

import bridge


class FakeCore:
    context = 256
    def count(self, s):
        return len(s.split())
    def generate(self, prompt, max_new_tokens, temperature, top_p, seed):
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        return dict(text="answer", prompt_tokens=self.count(prompt),
                    completion_tokens=1, finish_reason="stop", seconds=0.1)


class BridgeTests(unittest.TestCase):
    def test_exact_template(self):
        actual = bridge.render(bridge.SYSTEM, [
            ("user", "Hi"), ("assistant", "Hello"), ("user", "What now?")])
        self.assertEqual(actual, bridge.SYSTEM + " USER: Hi ASSISTANT: Hello</s>USER: What now? ASSISTANT:")

    def test_validated_messages(self):
        system, turns = bridge.validate_messages([
            {"role": "system", "content": "Custom"},
            {"role": "user", "content": "  A  "},
            {"role": "assistant", "content": "B"},
            {"role": "user", "content": " C "},
        ])
        self.assertEqual((system, turns), ("Custom", [("user", "A"), ("assistant", "B"), ("user", "C")]))

    def test_bad_messages(self):
        for bad in (None, {}, [], [None], [{"role":"assistant","content":"A"}],
                    [{"role":"user","content":[{"type":"image"}]}], [{"role":"user","content":"<vi_start>"}],
                    [{"role":"user","content":"</s>"}], [{"role":"user","content":" " }]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bridge.validate_messages(bad)

    def test_trim_oldest_pair(self):
        turns = [("user", "long "*30), ("assistant", "long "*30), ("user", "new")]
        result, n, dropped = bridge.fit_prompt(lambda x: len(x.split()), "sys", turns, 12, 4)
        self.assertEqual(result, "sys USER: new ASSISTANT:")
        self.assertEqual(dropped, 2)
        self.assertLessEqual(n+4, 12)

    def test_reject_oversized_new_turn(self):
        with self.assertRaises(ValueError):
            bridge.fit_prompt(len, "sys", [("user", "a"*100)], 50, 20)

    def test_chat_once(self):
        core = FakeCore()
        result = bridge.chat_once(core, [{"role":"user", "content":"Question"}], 10, 0, 0.9, 17)
        self.assertEqual(result["text"], "answer")
        self.assertTrue(core.prompt.endswith("USER: Question ASSISTANT:"))
        self.assertEqual(result["discarded_messages"], 0)
        self.assertEqual(core.max_new_tokens, 10)

    def test_default_uses_remaining_context(self):
        core = FakeCore()
        core.context = bridge.MAX_CONTEXT
        result = bridge.chat_once(core, [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "Follow-up"},
        ])
        self.assertEqual(result["discarded_messages"], 0)
        self.assertEqual(core.max_new_tokens, core.context - core.count(core.prompt))
        self.assertGreater(core.max_new_tokens, 2048)

    def test_auto_trims_only_when_no_completion_room(self):
        core = FakeCore()
        result = bridge.chat_once(core, [
            {"role": "user", "content": "old " * 300},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "new"},
        ])
        self.assertEqual(result["discarded_messages"], 2)
        self.assertEqual(core.max_new_tokens, core.context - core.count(core.prompt))

    def test_completion_budget(self):
        self.assertEqual(bridge.completion_budget(8192, 100), 8092)
        self.assertEqual(bridge.completion_budget(8192, 100, 4096), 4096)
        self.assertEqual(bridge.completion_budget(128, 127), 1)
        for args in ((128, 128), (128, 129), (128, 100, 29)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bridge.completion_budget(*args)

    def test_cli_default_context_and_token_cap(self):
        with patch.object(bridge, "HFCore") as core, patch.object(bridge, "repl") as repl:
            bridge.main(["chat"])
            self.assertEqual(core.call_args.args[2], bridge.MAX_CONTEXT)
            self.assertIsNone(repl.call_args.args[1].max_new_tokens)
            bridge.main(["--context", "4096", "chat", "--max-new-tokens", "3000"])
            self.assertEqual(core.call_args.args[2], 4096)
            self.assertEqual(repl.call_args.args[1].max_new_tokens, 3000)

    def test_invalid_generation_options(self):
        for values in ((True,0.7,.9,None), (0,.7,.9,None), (8192,.7,.9,None),
                       (1,float("nan"),.9,None),
                       (1,.7,0,None), (1,.7,.9,-1), (1,3,.9,None)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                bridge.generation_options(*values)

    def test_loopback_api(self):
        # Capture the actual handler and serve it on an OS-assigned port.
        orig = bridge.ThreadingHTTPServer
        ready = threading.Event()
        box = {}
        def bind(address, handler):
            self.assertEqual(address[0], "127.0.0.1")
            server = orig(("127.0.0.1", 0), handler)
            box["server"] = server
            ready.set()
            return server
        core = FakeCore()
        with patch.object(bridge, "ThreadingHTTPServer", bind):
            thread = threading.Thread(target=bridge.serve, args=(core, 0), daemon=True)
            thread.start()
            self.assertTrue(ready.wait(5))
            server = box["server"]
            base = "http://127.0.0.1:" + str(server.server_address[1])
            try:
                def post(payload):
                    req = urllib.request.Request(base + "/v1/chat/completions",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"})
                    return json.load(urllib.request.urlopen(req, timeout=5))
                self.assertEqual(json.load(urllib.request.urlopen(base+"/health", timeout=5))["status"],"ok")
                payload = {"model":bridge.MODEL_ID,"messages":[{"role":"user","content":"Hello"}],"max_tokens":5}
                out = post(payload)
                self.assertEqual(out["choices"][0]["message"]["content"], "answer")
                self.assertEqual(out["usage"]["completion_tokens"], 1)
                self.assertEqual(core.max_new_tokens, 5)
                for auto in ({k: v for k, v in payload.items() if k != "max_tokens"},
                             {**payload, "max_tokens": None}):
                    auto_out = post(auto)
                    self.assertEqual(core.max_new_tokens, core.context - auto_out["usage"]["prompt_tokens"])
                with self.assertRaises(urllib.error.HTTPError) as err:
                    post({**payload, "stream":True})
                self.assertEqual(err.exception.code,400)
                with self.assertRaises(urllib.error.HTTPError) as err:
                    post({**payload, "model":"other"})
                self.assertEqual(err.exception.code,400)
            finally:
                server.shutdown()
                thread.join(5)

    def test_safetensors_header_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"shard.safetensors"
            h = json.dumps({"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}).encode()
            p.write_bytes(struct.pack("<Q",len(h))+h+b"abcd")
            self.assertEqual(bridge.header(p)["x"]["shape"], [2])
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                bridge.header(p)

    def test_audit_metadata_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg = {"model_type":"llama","architectures":["LlamaForCausalLM"],"hidden_size":4096,
                   "num_hidden_layers":32,"vocab_size":32004}
            expected = {"lm_head.weight","model.embed_tokens.weight","model.norm.weight"}
            for i in range(32):
                expected.update(f"model.layers.{i}.{s}.weight" for s in (
                    "input_layernorm","post_attention_layernorm","mlp.down_proj","mlp.gate_proj",
                    "mlp.up_proj","self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj"))
            wm = {k:f"part{i%3}.safetensors" for i,k in enumerate(sorted(expected))}
            for name,obj in (("config.json",cfg),("added_tokens.json",dict(zip(bridge.VISUAL[:4],range(32000,32004)))),
                ("model.safetensors.index.json",{"weight_map":wm,"metadata":{"total_size":13476896768}})):
                (p/name).write_text(json.dumps(obj))
            info = bridge.audit(p, True)
            self.assertEqual(info["tensor_count"],291)
            self.assertFalse(info["verified_shard_headers"])
            self.assertEqual(info["parameter_count_from_index"], 6738448384)
            with self.assertRaises(FileNotFoundError):
                bridge.audit(p)


if __name__ == "__main__":
    unittest.main()
