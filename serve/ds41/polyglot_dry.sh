#!/usr/bin/env bash
# polyglot_dry.sh: polyglot_worker.py on two exercises without an engine: a stand-in for its API answers every request with the same sentence, in a
# container without a network that the worker's joins, as polyglot_side.sh has it. Shows what aider asks for (the settings), that the tests run and
# that the results land where they are read. A minute of one core.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
P=${POLY_DIR:?set POLY_DIR to the benchmark work directory} me="$(id -u):$(id -g)" cpus=${CPUS:-35,71}
cat > "$P/fake_api.py" <<'PY'
import http.server, json, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        print(json.dumps({k: v if k != "messages" else [len(v), sum(len(m["content"]) for m in v)] for k, v in q.items()}), file=sys.stderr, flush=True)
        body = json.dumps(dict(id="x", object="chat.completion", created=0, model=q["model"], choices=[dict(index=0, finish_reason="stop", message=dict(role="assistant", content="I would rather not."))],
                               usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15))).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", 8097), H).serve_forever()
PY
docker run -d --rm --name ds41-polydry --network none --cpuset-cpus "$cpus" --memory 512m -u "$me" -v "$P:/work" --entrypoint bash sfnx-run:cuda12.9.1 -c 'exec timeout 240 python3 /work/fake_api.py 2> /work/fake_api.log' > /dev/null
trap 'docker stop -t 2 ds41-polydry > /dev/null' EXIT
docker run --rm --pull=never --network container:ds41-polydry --cpuset-cpus "$cpus" --memory 4g --memory-swap 4g --pids-limit 2048 --security-opt no-new-privileges --cap-drop ALL --cap-add CHOWN --cap-add DAC_OVERRIDE \
    -u "$me" -v "$P:/work" -v "$here/polyglot_worker.py:/work/polyglot_worker.py:ro" -w /aider -e AIDER_DOCKER=1 -e AIDER_BENCHMARK_DIR=/work -e OPENAI_API_BASE=http://127.0.0.1:8097/v1 -e OPENAI_BASE_URL=http://127.0.0.1:8097/v1 -e OPENAI_API_KEY=none -e HOME=/work \
    -e PYTHONPATH= -e CARGO_HOME=/work/cargo -e GRADLE_USER_HOME=/work/gradle-home -e CARGO_NET_OFFLINE=true -e AIDER_ANALYTICS=false -e LITELLM_LOCAL_MODEL_COST_MAP=True -e EFFORT="${EFFORT:-high}" aider-polyglot:5dc9490 \
    timeout 200 python3 /work/polyglot_worker.py "${1:-dry}" "${POLY_MODEL:-openai/deepseek-v4.1-flash-1214-ud-q4_k_xl}" "${WORKERS:-2}" "${MOST:-2}" > "$P/dry.log" 2>&1 || echo "worker rc=$?"
echo "asked for:"; sort "$P/fake_api.log" | uniq -c | cut -c1-400; echo "results:"; tail -3 "$P/${1:-dry}.done.jsonl"; tail -2 "$P/dry.log"
