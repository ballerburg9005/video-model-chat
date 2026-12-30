#!/usr/bin/env bash
# Optional low-memory CPU-only smoke test of the actual language checkpoint.
# Uses a separate loopback daemon/model store; never contacts an existing Ollama instance.
set -euo pipefail
cd "$(dirname "$0")"
model_dir="${VILA_U_DIR:-.models/vila-u-7b-256/llm}"
model_dir="$(realpath "$model_dir")"
port="${SMOKE_PORT:-18765}"
work="$(pwd)/.smoke"
mkdir -p "$work"
python3 bridge.py --model-dir "$model_dir" inspect --hash > "$work/checkpoint.json"
# Ollama 0.6.4 panics when additional_special_tokens contains strings.
# Use an isolated staging directory with hardlinked weights and an equivalent
# object-form token map; never alter the official checkpoint or token IDs.
python3 - "$model_dir" "$work/import" <<'PY_STAGE'
import json, os, pathlib, shutil, sys
source, stage = map(pathlib.Path, sys.argv[1:])
stage.mkdir(parents=True, exist_ok=True)
for path in source.iterdir():
    if not path.is_file() or path.suffix not in (".json", ".model", ".safetensors"):
        continue
    target = stage / path.name
    if path.name == "special_tokens_map.json":
        obj = json.loads(path.read_text())
        obj["additional_special_tokens"] = [
            {"content": t, "lstrip": False, "rstrip": False, "normalized": False, "single_word": False}
            if isinstance(t, str) else t for t in obj["additional_special_tokens"]
        ]
        target.write_text(json.dumps(obj))
    elif not target.exists():
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)
    else:
        if path.stat().st_size != target.stat().st_size:
            raise RuntimeError(f"Stale staged file: {target}; remove staging directory and retry.")
PY_STAGE
python3 - "$port" <<'PY'
import socket, sys
with socket.socket() as s:
    s.bind(("127.0.0.1", int(sys.argv[1])))
PY
export OLLAMA_HOST="127.0.0.1:$port"
export OLLAMA_MODELS="$work/models"
export OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=0
export OLLAMA_LOAD_TIMEOUT=20m
export CUDA_VISIBLE_DEVICES="" OLLAMA_LLM_LIBRARY=cpu
ollama serve > "$work/ollama.log" 2>&1 &
pid=$!
cleanup() { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for i in $(seq 1 60); do
    kill -0 "$pid"
    if curl --silent --fail --max-time 2 "http://$OLLAMA_HOST/api/version" > /dev/null; then break; fi
    sleep 1
done
curl --silent --fail --max-time 5 "http://$OLLAMA_HOST/api/version" > /dev/null
printf 'FROM %s\n' "$work/import" > "$work/Modelfile"
ollama create vila-u-smoke --file "$work/Modelfile" --quantize Q2_K
python3 - "$work/request.json" <<'PY'
import bridge, json, sys
prompt = bridge.render(bridge.SYSTEM,[("user","A person drops a glass cup onto a concrete floor. What usually happens?")])
with open(sys.argv[1],"w") as f:
    json.dump({"model":"vila-u-smoke","prompt":prompt,"raw":True,"stream":False,"keep_alive":0,
        "options":{"num_ctx":256,"num_thread":1,"num_gpu":0,"num_predict":24,"temperature":0,
                   "stop":list(bridge.VISUAL[:4])}},f)
PY
curl --fail --silent --show-error --max-time 1200 "http://$OLLAMA_HOST/api/generate" \
    -H 'Content-Type: application/json' --data-binary "@$work/request.json" > "$work/response.json"
python3 - "$work/response.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d.get("done") and d.get("eval_count",0)>0 and d.get("response","").strip(),d
print(json.dumps({"actual_model_cpu_q2_k":True,"response":d["response"].strip(),
                  "tokens":d["eval_count"],"seconds":d.get("eval_duration",0)/1e9},indent=2))
PY
