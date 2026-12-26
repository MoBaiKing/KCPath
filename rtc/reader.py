#!/usr/bin/env python3
"""KCPath Frozen Verifier 的本地 vLLM 服务和客户端。"""

import argparse
import base64
import io
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtc import data as D  # noqa: E402

MODEL = "Qwen3.6-35B-A3B-FP8"


class Client:
    """按题文分配请求，按输入顺序返回结果。chunk=0 时每个服务一次接收所有题。"""

    def __init__(self, ready_files, wait=3600, stop=lambda: False, chunk=128):
        if isinstance(ready_files, (str, Path)):
            ready_files = [ready_files]
        self.files = [Path(f) for f in ready_files]
        if not self.files or chunk < 0:
            raise ValueError("请提供至少一个 ready 文件，chunk 必须非负")
        self.wait, self.stop, self.chunk = wait, stop, chunk

    def _ports(self):
        records = (D.read_json(f) for f in self.files)
        return [r["port"] for r in records if r and r.get("ready")]

    def _post(self, items, words, slot):
        body = json.dumps(dict(items=items, words=words), ensure_ascii=False).encode()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        start = time.monotonic()
        while not self.stop():
            ports = self._ports()
            for port in ports[slot:] + ports[:slot]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{int(port)}/pick", body, {"Content-Type": "application/json"}
                )
                try:
                    with opener.open(req, timeout=1800) as response:
                        result = json.load(response)
                except (OSError, json.JSONDecodeError):
                    continue
                if "error" in result:
                    raise ValueError(result["error"])
                if len(result["p"]) != len(items):
                    raise ValueError("核验返回的题数不符")
                return result["p"]
            if time.monotonic() - start >= self.wait:
                raise TimeoutError("核验服务长时间不可用")
            time.sleep(3)
        raise InterruptedError("收到停止信号")

    def pick(self, items, words):
        if not items:
            return []
        n = max(1, len(self._ports()))
        parts = [[] for _ in range(n)]
        for i, item in enumerate(items):
            parts[zlib.crc32(item["text"].encode()) % n].append(i)
        out = [None] * len(items)

        def send(slot):
            indices = parts[slot]
            size = self.chunk or len(items)
            for start in range(0, len(indices), size):
                batch = indices[start : start + size]
                scores = self._post([items[i] for i in batch], words, slot)
                for i, score in zip(batch, scores):
                    out[i] = score

        with ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(send, range(n)))
        return out


@lru_cache(maxsize=4000)
def image(path):
    """在白底上合成图片，再按像素预算缩放，边长对齐到 32。"""
    im = D.render_white(path)
    w, h = im.size
    scale = min(1.0, (147456 / (w * h)) ** 0.5)
    size = tuple(max(32, round(v * scale / 32) * 32) for v in (w, h))
    if im.size != size:
        im = im.resize(size)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return dict(type="image_url", image_url=dict(url=url))


class Engine:
    def __init__(self):
        from vllm import LLM

        folder = Path(os.environ.get("KCPATH_VERIFIER", str(ROOT / "models" / MODEL))).expanduser()
        if not (folder / "config.json").is_file() or not any(folder.glob("*.safetensors")):
            raise FileNotFoundError(f"请将 KCPATH_VERIFIER 指向 {MODEL} 权重目录，当前为 {folder}")
        self.llm = LLM(
            model=str(folder),
            max_model_len=8192,
            gpu_memory_utilization=0.05,
            kv_cache_memory_bytes=4 * 1024**3,
            max_num_seqs=96,
            limit_mm_per_prompt=dict(image=3),
            enable_prefix_caching=True,
            seed=200404,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def choose(self, items, words):
        """读取首个生成位置的 logprobs，在候选词之间归一化。"""
        from vllm import SamplingParams

        ids = [self.tokenizer.encode(w, add_special_tokens=False)[0] for w in words]
        messages = []
        for item in items:
            content = [image(p) for p in item.get("images", [])]
            content.append(dict(type="text", text=item["text"]))
            messages.append([dict(role="user", content=content)])
        responses = self.llm.chat(
            messages,
            SamplingParams(temperature=0.0, max_tokens=1, logprobs=20),
            chat_template_kwargs=dict(enable_thinking=False),
            use_tqdm=False,
        )
        out = []
        for response in responses:
            top = response.outputs[0].logprobs[0]
            scores = [math.exp(top[i].logprob) if i in top else 1e-6 for i in ids]
            total = sum(scores)
            out.append([s / total for s in scores])
        return out


def serve(engine, port, ready):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/pick":
                self.send_error(404)
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                # vLLM 的同步引擎同一时间只处理一批。
                with lock:
                    result = dict(p=engine.choose(request["items"], request["words"]))
            except Exception as exc:
                result = dict(error=f"{type(exc).__name__}: {exc}")
            body = json.dumps(result, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    actual_port = server.server_address[1]
    D.write_json(ready, dict(ready=True, port=actual_port, pid=os.getpid(), model=MODEL, at=D.now()))
    print("就绪", MODEL, actual_port, flush=True)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args()
    args.ready.unlink(missing_ok=True)
    engine = Engine()
    engine.choose([dict(text="1+1=2 对吗？只回答“是”或“否”。", images=[])] * 4, ["是", "否"])
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        with serve(engine, args.port, args.ready) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        args.ready.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
