#!/usr/bin/env python3
"""
⚡ Bare-Metal LLM Engine - Zero-Dependency Web Server & SSE Streaming API
Connects HTML Web UI to infer_engine.exe with live token streaming and hardware telemetry.
"""

import sys
import os
import glob
import json
import time
import subprocess
import threading
import urllib.parse
import socketserver
from http.server import HTTPServer, BaseHTTPRequestHandler

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PORT = 8999
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# the engine binary: infer_engine.exe on Windows, build/infer_engine elsewhere
def _find_engine():
    names = ["infer_engine.exe", "infer_engine",
             os.path.join("build", "infer_engine"),
             os.path.join("build", "infer_engine.exe")]
    for n in names:
        p = os.path.join(BASE_DIR, n)
        if os.path.isfile(p):
            return p
    return os.path.join(BASE_DIR, "infer_engine.exe")


ENGINE_EXE = _find_engine()

# Download task state
download_state = {
    "active": False,
    "preset": "",
    "progress": 0,
    "speed": "0 KB/s",
    "status": "idle",
    "error": ""
}

class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

class LLMServerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Clean console logging
        sys.stdout.write(f"[*] {self.address_string()} - {format%args}\n")
        sys.stdout.flush()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        url_parsed = urllib.parse.urlparse(self.path)
        path = url_parsed.path

        if path in ["/", "/index.html"]:
            html_path = os.path.join(BASE_DIR, "index.html")
            if not os.path.exists(html_path):
                self.send_error(404, "index.html not found")
                return

            with open(html_path, "rb") as f:
                content = f.read()

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(content)
            return

        elif path == "/api/models":
            gguf_files = glob.glob(os.path.join(BASE_DIR, "*.gguf"))
            models = []
            for f in gguf_files:
                name = os.path.basename(f)
                size_mb = os.path.getsize(f) / (1024 * 1024)
                models.append({
                    "name": name,
                    "path": f,
                    "size_mb": round(size_mb, 1),
                    "size_str": f"{size_mb / 1024:.2f} GB" if size_mb > 1024 else f"{size_mb:.1f} MB"
                })
            payload = json.dumps({"models": models}).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)
            return

        elif path == "/api/presets":
            try:
                import download_model
                presets = []
                for k, v in download_model.PRESETS.items():
                    target_file = os.path.join(BASE_DIR, v["file"])
                    installed = os.path.exists(target_file)
                    presets.append({
                        "key": k,
                        "file": v["file"],
                        "desc": v["desc"],
                        "url": v["url"],
                        "installed": installed
                    })
                payload = json.dumps({"presets": presets}).encode("utf-8")
            except Exception as e:
                payload = json.dumps({"error": str(e), "presets": []}).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)
            return

        elif path == "/api/download_status":
            payload = json.dumps(download_state).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_error(404, "Not Found")

    def do_POST(self):
        url_parsed = urllib.parse.urlparse(self.path)
        path = url_parsed.path

        if path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body)

            model = data.get("model", "qwen2.5-coder-0.5b-instruct-q4_0.gguf")
            prompt = data.get("prompt", "")
            system_prompt = data.get("system_prompt", None)
            temp = str(data.get("temp", 0.7))
            top_p = str(data.get("top_p", 0.9))
            repeat_penalty = str(data.get("repeat_penalty", 1.15))
            max_tokens = str(data.get("max_tokens", 512))
            threads = str(data.get("threads", 12))
            raw_mode = data.get("raw_mode", False)
            uncensored = data.get("uncensored", True)

            model_path = os.path.join(BASE_DIR, model) if not os.path.isabs(model) else model
            if not os.path.exists(model_path):
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({"error": f"Model file not found: {model}"}).encode("utf-8"))
                return

            if not os.path.exists(ENGINE_EXE):
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "infer_engine.exe not found. Please build it first."}).encode("utf-8"))
                return

            # Build command line
            cmd = [
                ENGINE_EXE,
                "-m", model_path,
                "-p", prompt,
                "-t", threads,
                "--temp", temp,
                "--top-p", top_p,
                "--repeat-penalty", repeat_penalty,
                "-n", max_tokens,
                "--json"        # newline-delimited JSON stream
            ]

            if raw_mode:
                cmd.append("--raw")
            elif system_prompt:
                cmd.extend(["-s", system_prompt])
            elif uncensored:
                cmd.append("--uncensored")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=BASE_DIR
                )

                # The engine emits one JSON object per line:
                #   {"t":"<token text>"}          for every generated token
                #   {"done":true,"stats":{...}}   once, at the end
                stats_obj = {}
                for line in iter(proc.stdout.readline, ''):
                    if not line:
                        break
                    line = line.strip()
                    if not line or line[0] != "{":
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "t" in obj:
                        payload = json.dumps({"token": obj["t"]})
                        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    elif obj.get("done"):
                        raw = obj.get("stats", {})
                        stats_obj = {
                            "prompt_speed": f"{raw.get('prompt_speed', 0):.2f} tok/s",
                            "gen_speed":    f"{raw.get('gen_speed', 0):.2f} tok/s",
                            "ttft":         f"{raw.get('ttft_ms', 0):.2f} ms",
                            "peak_ram":     f"{raw.get('peak_ram_mb', 0):.2f} MB",
                            "isa":          raw.get("isa", ""),
                            "threads":      raw.get("threads", 0),
                        }

                proc.wait()

                payload = json.dumps({"done": True, "stats": stats_obj})
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()

            except Exception as e:
                payload = json.dumps({"error": str(e), "done": True})
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()

            return

        elif path == "/api/download":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body)
            preset_key = data.get("preset", "")

            if download_state["active"]:
                payload = json.dumps({"error": "Another download is already in progress."}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(payload)
                return

            def run_dl(preset):
                global download_state
                download_state["active"] = True
                download_state["preset"] = preset
                download_state["status"] = "downloading"
                download_state["progress"] = 0
                download_state["error"] = ""

                try:
                    cmd = [sys.executable, os.path.join(BASE_DIR, "download_model.py"), "--preset", preset]
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=BASE_DIR)
                    for line in proc.stdout:
                        if "%" in line:
                            parts = line.split("%")[0].strip().split()
                            if parts:
                                try:
                                    pct = float(parts[-1])
                                    download_state["progress"] = pct
                                except:
                                    pass
                    proc.wait()
                    download_state["status"] = "completed" if proc.returncode == 0 else "failed"
                except Exception as ex:
                    download_state["status"] = "failed"
                    download_state["error"] = str(ex)
                finally:
                    download_state["active"] = False

            t = threading.Thread(target=run_dl, args=(preset_key,), daemon=True)
            t.start()

            payload = json.dumps({"message": f"Download started for preset {preset_key}"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_error(404, "Not Found")

def run_server():
    server_address = ("127.0.0.1", PORT)
    httpd = ThreadingHTTPServer(server_address, LLMServerHandler)
    print(f"\n================================================================================")
    print(f"  ⚡ BARE-METAL C/CUDA LLM WEB ENGINE LIVE AT: http://127.0.0.1:{PORT}")
    print(f"  Target: AMD Ryzen 5 5600H (Zen 3 AVX2) | NVIDIA GTX 1650 | 8GB RAM Zero-Copy")
    print(f"================================================================================\n", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down server cleanly...")
        httpd.server_close()

if __name__ == "__main__":
    run_server()
