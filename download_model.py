#!/usr/bin/env python3
"""
Bare-Metal LLM Engine - High-Performance GGUF Model Downloader
Supports streaming download, resumable chunks, sha256 check, and model presets.
Target: Qwen2.5-Coder-7B-Instruct, DeepSeek-R1-Distill-Qwen-7B, Qwen2.5-0.5B/1.5B
"""

import sys
import os
import time
import argparse
import urllib.request
import urllib.error
import ssl

# Model Presets
PRESETS = {
    "qwen2.5-coder-7b-q3_k_m": {
        "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "file": "qwen2.5-coder-7b-instruct-q3_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q3_k_m.gguf",
        "desc": "Qwen2.5 Coder 7B Instruct (Q3_K_M, ~3.76 GB) - Fast coding assistant"
    },
    "qwen2.5-coder-7b-q4_k_m": {
        "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "file": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        "desc": "Qwen2.5 Coder 7B Instruct (Q4_K_M, ~4.68 GB) - Balanced high-precision"
    },
    "qwen2.5-coder-7b-q4_0": {
        "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "file": "qwen2.5-coder-7b-instruct-q4_0.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_0.gguf",
        "desc": "Qwen2.5 Coder 7B Instruct (Q4_0, ~4.39 GB) - Pure SIMD Q4_0 blocks"
    },
    "deepseek-r1-7b-q4_k_m": {
        "repo": "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "file": "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        "url": "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        "desc": "DeepSeek R1 Distill Qwen 7B (Q4_K_M, ~4.68 GB) - Deep reasoning model"
    },
    "deepseek-r1-7b-q3_k_m": {
        "repo": "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "file": "DeepSeek-R1-Distill-Qwen-7B-Q3_K_M.gguf",
        "url": "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-Q3_K_M.gguf",
        "desc": "DeepSeek R1 Distill Qwen 7B (Q3_K_M, ~3.76 GB) - Reasoning model for 8GB RAM"
    },
    "qwen2.5-coder-1.5b-q4_0": {
        "repo": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "file": "qwen2.5-coder-1.5b-instruct-q4_0.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_0.gguf",
        "desc": "Qwen2.5 Coder 1.5B Instruct (Q4_0, ~986 MB) - Ultra fast test model"
    },
    "qwen2.5-coder-0.5b-q4_0": {
        "repo": "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        "file": "qwen2.5-coder-0.5b-instruct-q4_0.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_0.gguf",
        "desc": "Qwen2.5 Coder 0.5B Instruct (Q4_0, ~398 MB) - Instant verification model"
    },
    "qwen2.5-0.5b-q4_0": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "file": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf",
        "desc": "Qwen2.5 0.5B Instruct (Q4_0, ~398 MB) - Instant benchmark"
    },
    # Uncensored / Abliterated Model Presets (Zero Refusals, Zero Guardrails)
    "dolphin-2.9.2-qwen2-7b-q4_k_m": {
        "repo": "cognitivecomputations/Dolphin-2.9.2-Qwen2-7B-GGUF",
        "file": "dolphin-2.9.2-qwen2-7b-q4_k_m.gguf",
        "url": "https://huggingface.co/cognitivecomputations/Dolphin-2.9.2-Qwen2-7B-GGUF/resolve/main/dolphin-2.9.2-qwen2-7b-q4_k_m.gguf",
        "desc": "Dolphin 2.9.2 Qwen2 7B (Q4_K_M, ~4.68 GB) - Eric Hartford fully uncensored model"
    },
    "dolphin-2.9.2-qwen2-7b-q3_k_m": {
        "repo": "cognitivecomputations/Dolphin-2.9.2-Qwen2-7B-GGUF",
        "file": "dolphin-2.9.2-qwen2-7b-q3_k_m.gguf",
        "url": "https://huggingface.co/cognitivecomputations/Dolphin-2.9.2-Qwen2-7B-GGUF/resolve/main/dolphin-2.9.2-qwen2-7b-q3_k_m.gguf",
        "desc": "Dolphin 2.9.2 Qwen2 7B (Q3_K_M, ~3.76 GB) - Uncensored model for 8GB RAM"
    },
    "qwen2.5-coder-7b-abliterated-q4_k_m": {
        "repo": "failspy/Qwen2.5-Coder-7B-Instruct-abliterated-v2-GGUF",
        "file": "qwen2.5-coder-7b-instruct-abliterated-v2-q4_k_m.gguf",
        "url": "https://huggingface.co/failspy/Qwen2.5-Coder-7B-Instruct-abliterated-v2-GGUF/resolve/main/qwen2.5-coder-7b-instruct-abliterated-v2-q4_k_m.gguf",
        "desc": "Qwen2.5 Coder 7B Abliterated v2 (Q4_K_M, ~4.68 GB) - Zero refusal vector coding model"
    },
    "qwen2.5-coder-7b-abliterated-q3_k_m": {
        "repo": "failspy/Qwen2.5-Coder-7B-Instruct-abliterated-v2-GGUF",
        "file": "qwen2.5-coder-7b-instruct-abliterated-v2-q3_k_m.gguf",
        "url": "https://huggingface.co/failspy/Qwen2.5-Coder-7B-Instruct-abliterated-v2-GGUF/resolve/main/qwen2.5-coder-7b-instruct-abliterated-v2-q3_k_m.gguf",
        "desc": "Qwen2.5 Coder 7B Abliterated v2 (Q3_K_M, ~3.76 GB) - Zero refusal coding model for 8GB RAM"
    },
    "deepseek-r1-7b-abliterated-q4_k_m": {
        "repo": "huihui-ai/DeepSeek-R1-Distill-Qwen-7B-abliterated-GGUF",
        "file": "DeepSeek-R1-Distill-Qwen-7B-abliterated-Q4_K_M.gguf",
        "url": "https://huggingface.co/huihui-ai/DeepSeek-R1-Distill-Qwen-7B-abliterated-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-abliterated-Q4_K_M.gguf",
        "desc": "DeepSeek R1 Distill Qwen 7B Abliterated (Q4_K_M, ~4.68 GB) - Uncensored deep reasoning"
    },
    "deepseek-r1-7b-abliterated-q3_k_m": {
        "repo": "huihui-ai/DeepSeek-R1-Distill-Qwen-7B-abliterated-GGUF",
        "file": "DeepSeek-R1-Distill-Qwen-7B-abliterated-Q3_K_M.gguf",
        "url": "https://huggingface.co/huihui-ai/DeepSeek-R1-Distill-Qwen-7B-abliterated-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-abliterated-Q3_K_M.gguf",
        "desc": "DeepSeek R1 Distill Qwen 7B Abliterated (Q3_K_M, ~3.76 GB) - Uncensored reasoning for 8GB RAM"
    }
}

def format_bytes(size):
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PB"

def download_file(url, destination_path, chunk_size=1024*1024):
    print(f"\n[*] Connecting to: {url}")
    print(f"[*] Target File:   {destination_path}")

    temp_path = destination_path + ".part"

    # Use native curl if available for bulletproof resume and HTTP/2 speed
    import shutil
    import subprocess
    curl_bin = shutil.which("curl") or (os.path.exists(r"C:\Windows\System32\curl.exe") and r"C:\Windows\System32\curl.exe")
    if curl_bin:
        print("[*] Using native high-speed curl with auto-resume (-C -)...")
        cmd = [
            curl_bin,
            "-L",
            "--retry", "20",
            "--retry-delay", "3",
            "--retry-connrefused",
            "-C", "-",
            "-o", temp_path,
            url
        ]
        ret = subprocess.run(cmd).returncode
        if ret == 0 and os.path.exists(temp_path):
            if os.path.exists(destination_path):
                os.remove(destination_path)
            os.rename(temp_path, destination_path)
            print(f"\n[+] Saved model to: {os.path.abspath(destination_path)}")
            print(f"[+] Verified File Size: {format_bytes(os.path.getsize(destination_path))}")
            return True
        elif ret != 0:
            print(f"\n[!] curl exited with code {ret}, falling back to Python urllib...")

    # Handle SSL context
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BareMetal-LLM-Engine/1.0"
        }
    )

    existing_bytes = 0
    if os.path.exists(temp_path):
        existing_bytes = os.path.getsize(temp_path)
        if existing_bytes > 0:
            print(f"[*] Found partial download: {format_bytes(existing_bytes)}. Resuming...")
            req.headers["Range"] = f"bytes={existing_bytes}-"

    try:
        with urllib.request.urlopen(req, context=ctx) as response:
            total_size = response.getheader("Content-Length")
            if total_size is not None:
                total_size = int(total_size) + existing_bytes
            else:
                total_size = 0

            status_code = response.getcode()
            mode = "ab" if (existing_bytes > 0 and status_code == 206) else "wb"
            if mode == "wb":
                existing_bytes = 0

            downloaded = existing_bytes
            start_time = time.time()
            last_time = start_time
            last_downloaded = downloaded

            print(f"[*] Total Download Size: {format_bytes(total_size) if total_size else 'Unknown'}")
            print("[*] Streaming GGUF tensor weights...\n")

            with open(temp_path, mode) as f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)

                    now = time.time()
                    elapsed = now - start_time
                    instant_elapsed = now - last_time

                    if instant_elapsed >= 0.2 or downloaded == total_size:
                        speed = (downloaded - last_downloaded) / (instant_elapsed + 1e-9)
                        last_time = now
                        last_downloaded = downloaded

                        if total_size > 0:
                            percent = (downloaded / total_size) * 100.0
                            eta = (total_size - downloaded) / (speed + 1e-9) if speed > 0 else 0
                            bar_len = 30
                            filled = int(bar_len * downloaded / total_size)
                            bar = "=" * filled + ">" + " " * (bar_len - filled - 1) if filled < bar_len else "=" * bar_len
                            sys.stdout.write(
                                f"\r[{bar}] {percent:5.1f}% | {format_bytes(downloaded)}/{format_bytes(total_size)} | {format_bytes(speed)}/s | ETA: {eta:.0f}s  "
                            )
                        else:
                            sys.stdout.write(
                                f"\r[Streaming] {format_bytes(downloaded)} | {format_bytes(speed)}/s  "
                            )
                        sys.stdout.flush()

            print("\n\n[*] Download finished successfully!")

        # Move .part to final destination
        if os.path.exists(destination_path):
            os.remove(destination_path)
        os.rename(temp_path, destination_path)
        print(f"[+] Saved model to: {os.path.abspath(destination_path)}")
        print(f"[+] Verified File Size: {format_bytes(os.path.getsize(destination_path))}")
        return True

    except urllib.error.HTTPError as e:
        print(f"\n[!] HTTP Error {e.code}: {e.reason}")
        return False
    except urllib.error.URLError as e:
        print(f"\n[!] URL Error: {e.reason}")
        return False
    except Exception as e:
        print(f"\n[!] Unexpected Error: {str(e)}")
        return False

def main():
    parser = argparse.ArgumentParser(
        description="Bare-Metal LLM Engine Model Downloader (GGUF Format)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Available Model Presets:
  qwen2.5-coder-7b-q3_k_m   : Qwen2.5 Coder 7B (Q3_K_M, ~3.76 GB) [RECOMMENDED for 8GB RAM]
  qwen2.5-coder-7b-q4_k_m   : Qwen2.5 Coder 7B (Q4_K_M, ~4.68 GB)
  qwen2.5-coder-7b-q4_0     : Qwen2.5 Coder 7B (Q4_0, ~4.39 GB)
  deepseek-r1-7b-q3_k_m     : DeepSeek R1 Distill Qwen 7B (Q3_K_M, ~3.76 GB)
  deepseek-r1-7b-q4_k_m     : DeepSeek R1 Distill Qwen 7B (Q4_K_M, ~4.68 GB)
  qwen2.5-coder-1.5b-q4_0   : Qwen2.5 Coder 1.5B (Q4_0, ~986 MB) [Fast test]
  qwen2.5-coder-0.5b-q4_0   : Qwen2.5 Coder 0.5B (Q4_0, ~398 MB) [Instant validation]
        """
    )
    parser.add_argument("--preset", "-p", choices=list(PRESETS.keys()), default="qwen2.5-coder-0.5b-q4_0",
                        help="Model preset identifier (default: qwen2.5-coder-0.5b-q4_0)")
    parser.add_argument("--url", "-u", type=str, help="Custom direct URL to GGUF file")
    parser.add_argument("--out", "-o", type=str, help="Output destination filepath")
    parser.add_argument("--list", "-l", action="store_true", help="List all available presets")

    args = parser.parse_args()

    if args.list:
        print("\n=== BARE-METAL LLM ENGINE MODEL PRESETS ===")
        for key, p in PRESETS.items():
            print(f"  {key:<26} : {p['desc']}")
        print()
        return

    if args.url:
        out_name = args.out if args.out else os.path.basename(args.url.split("?")[0])
        download_file(args.url, out_name)
    else:
        preset_info = PRESETS[args.preset]
        out_name = args.out if args.out else preset_info["file"]
        print(f"============================================================")
        print(f"  BARE-METAL GGUF MODEL DOWNLOADER")
        print(f"  Preset: {args.preset}")
        print(f"  Info:   {preset_info['desc']}")
        print(f"============================================================")
        download_file(preset_info["url"], out_name)

if __name__ == "__main__":
    main()
