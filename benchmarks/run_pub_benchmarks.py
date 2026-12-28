#!/usr/bin/env python3
"""Wave 84 Publication-Grade Benchmark Suite on GPU 1 (:8089).
Zero impact on live GPU 0 (:8080). Produces reproducible, raw JSON proof for GitHub & Hugging Face:
  1. Stock llama.cpp b13507-rocm-10.0 & b13507-vulkan on the EXACT same R9700 GPU 1:
     - llama-bench (pp1024, pp4096, tg256, d=0/4096/16384, -fa 1)
     - llama-server live 15-prompt Hard Cold Normal Suite (Code/Prose/Reasoning, T=1.0)
  2. Certified Wave 83 ie-serve (GPU 1 :8089, 262K ctx, FP8 13-Global KV, Vision, DFlash-W71, IE_TREE_SIGMA=0.85):
     - Full HumanEval 164/164 (real Python unit-test execution, T=1.0)
     - Full GSM8K 100/100 (T=1.0)
     - Expanded BFCL v3 (400 stratified items, 0/0 JSON/header leak check)
     - Multi-concurrency serving (1, 2, 4 parallel chats -> aggregate & per-slot tok/s)
     - Vision image encode latency (512x512 PNG, 3 runs)
"""
import base64, concurrent.futures, io, json, os, re, struct, subprocess, sys, time, urllib.request, zlib
from pathlib import Path

sys.path.insert(0, r"E:\AI\muse-glimmer-hillclimb\w53_bench")
sys.path.insert(0, r"E:\AI\muse-glimmer-hillclimb\w68")
import official_bench as ob
import run_w68_final_ab as ab

OUT = Path(r"E:\AI\muse-glimmer-hillclimb\w84_release\benchmarks")
OUT.mkdir(parents=True, exist_ok=True)

MODEL = r"E:\AI\models\gguf\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
LORA  = r"E:\AI\models\gguf\Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"
MMPROJ = r"E:\AI\models\gguf\Muse-Glimmer-1.5-30B-GGUF\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
DFLASH = r"E:\AI\muse-glimmer-rdna4\bin\dflash-w71-g256-cq4.gguf"
MAP32K = r"E:\AI\muse-glimmer-rdna4\shortlists\mg-map-32768-cpr.manifest.json"
IE_SRV = r"E:\AI\muse-glimmer-rdna4\bin\ie-serve.exe"
IE_HSACO = r"E:\AI\muse-glimmer-rdna4\bin\ie_kernels.hsaco"

LLAMA_ROCM_BENCH = r"E:\AI\llama.cpp\b13507-rocm-10.0\llama-bench.exe"
LLAMA_ROCM_SRV   = r"E:\AI\llama.cpp\b13507-rocm-10.0\llama-server.exe"
LLAMA_VULK_BENCH = r"E:\AI\llama.cpp\b13507-vulkan\llama-bench.exe"
LLAMA_VULK_SRV   = r"E:\AI\llama.cpp\b13507-vulkan\llama-server.exe"
ROCM_PATH = (
    r"E:\Metacortex\runtime\kev-gpu\Lib\site-packages\_rocm_sdk_libraries\bin;"
    r"E:\Metacortex\runtime\kev-gpu\Lib\site-packages\_rocm_sdk_core\bin;"
)


def rocm_env_gpu1():
    env = os.environ.copy()
    env["PATH"] = ROCM_PATH + env.get("PATH", "")
    env["HIP_VISIBLE_DEVICES"] = "1"
    env["ROCR_VISIBLE_DEVICES"] = "1"
    env["IE_DXGI_ADAPTER"] = "1"
    return env


def wait_health(port: int, timeout_s: int = 240, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited early rc={proc.returncode}")
        for ep in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{ep}", timeout=2) as r:
                    if r.status == 200:
                        return round(time.time() - t0, 1)
            except Exception:
                pass
        time.sleep(1.5)
    raise RuntimeError(f"Server on :{port} health timeout")


def run_15prompt_against_url(base_url: str, model_id: str, tag: str, max_tokens: int = 512, temperature: float = 1.0):
    """Run exact same 15-prompt Hard Cold Normal Suite (Code/Prose/Reasoning) against any OpenAI-compatible server."""
    print(f"\n=== 15-PROMPT HARD COLD NORMAL [{tag}] @ {base_url} (T={temperature}) ===", flush=True)
    # Warmup 1 short request
    try:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps({"model": model_id, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16, "temperature": 0.0}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=120).read()
    except Exception:
        pass

    dom_res = {}
    for dom in ("coding", "prose", "reasoning"):
        prompts = ab.PROMPTS[dom]
        per_tps = []
        tot_tok, tot_sec = 0, 0.0
        for pi, pr in enumerate(prompts):
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": pr}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": 0.95,
                "top_k": 64,
                "stream": False,
            }
            t0 = time.time()
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode())
            dt = time.time() - t0
            ct = int(data.get("usage", {}).get("completion_tokens", 0))
            tps = ct / max(dt, 1e-6)
            per_tps.append(round(tps, 1))
            tot_tok += ct
            tot_sec += dt
        agg = round(tot_tok / max(tot_sec, 1e-6), 1)
        p50 = round(sorted(per_tps)[len(per_tps) // 2], 1)
        dom_res[dom] = {"agg_tps": agg, "p50_tps": p50, "toks": tot_tok, "sec": round(tot_sec, 2), "per_prompt": per_tps}
        print(f"  {dom:10s}: agg={agg:6.1f} tok/s  p50={p50:6.1f}  ({tot_tok} tok / {tot_sec:.1f}s)  {per_tps}", flush=True)
    gm = round((dom_res["coding"]["agg_tps"] * dom_res["prose"]["agg_tps"] * dom_res["reasoning"]["agg_tps"]) ** (1.0 / 3.0), 1)
    dom_res["geomean_3dom"] = gm
    print(f"  >>> [{tag}] 3-DOMAIN GEOMEAN (T={temperature}) = {gm} tok/s <<<", flush=True)
    return dom_res


def run_llama_cpp_benchmarks():
    res = {"rocm": {}, "vulkan": {}}
    env_r = rocm_env_gpu1()

    # 1A. llama-bench ROCm 10.0
    print("\n================ PART 1A: llama.cpp b13507-rocm-10.0 llama-bench ================", flush=True)
    cmd_rb = [LLAMA_ROCM_BENCH, "-m", MODEL, "-ngl", "99", "-fa", "1", "-p", "1024,4096", "-n", "256", "-d", "0,4096,16384", "-r", "3", "-o", "json"]
    r = subprocess.run(cmd_rb, env=env_r, capture_output=True, text=True)
    (OUT / "llama_bench_rocm.raw.txt").write_text(r.stdout + "\n---STDERR---\n" + r.stderr, encoding="utf-8", errors="replace")
    if r.returncode == 0:
        try:
            rows = json.loads(r.stdout)
            res["rocm"]["llama_bench"] = [
                {"n_prompt": x["n_prompt"], "n_gen": x["n_gen"], "n_depth": x["n_depth"],
                 "avg_ts": round(x["avg_ts"], 2), "stddev_ts": round(x["stddev_ts"], 2)}
                for x in rows
            ]
            for x in res["rocm"]["llama_bench"]:
                print(f"  [ROCm bench] p={x['n_prompt']:4d} n={x['n_gen']:3d} d={x['n_depth']:5d} -> {x['avg_ts']:7.2f} +/- {x['stddev_ts']:.2f} tok/s", flush=True)
        except Exception as e:
            res["rocm"]["llama_bench_err"] = str(e)
    else:
        res["rocm"]["llama_bench_rc"] = r.returncode
        print(f"  [ROCm bench FAILED rc={r.returncode}] {r.stderr[-400:]}", flush=True)

    # 1B. llama-bench Vulkan (Vulkan1 = GPU 1)
    print("\n================ PART 1B: llama.cpp b13507-vulkan llama-bench ================", flush=True)
    cmd_vb = [LLAMA_VULK_BENCH, "-m", MODEL, "-dev", "Vulkan1", "-ngl", "99", "-fa", "1", "-p", "1024,4096", "-n", "256", "-d", "0,4096,16384", "-r", "3", "-o", "json"]
    r = subprocess.run(cmd_vb, capture_output=True, text=True)
    (OUT / "llama_bench_vulkan.raw.txt").write_text(r.stdout + "\n---STDERR---\n" + r.stderr, encoding="utf-8", errors="replace")
    if r.returncode == 0:
        try:
            rows = json.loads(r.stdout)
            res["vulkan"]["llama_bench"] = [
                {"n_prompt": x["n_prompt"], "n_gen": x["n_gen"], "n_depth": x["n_depth"],
                 "avg_ts": round(x["avg_ts"], 2), "stddev_ts": round(x["stddev_ts"], 2)}
                for x in rows
            ]
            for x in res["vulkan"]["llama_bench"]:
                print(f"  [Vulk bench] p={x['n_prompt']:4d} n={x['n_gen']:3d} d={x['n_depth']:5d} -> {x['avg_ts']:7.2f} +/- {x['stddev_ts']:.2f} tok/s", flush=True)
        except Exception as e:
            res["vulkan"]["llama_bench_err"] = str(e)
    else:
        res["vulkan"]["llama_bench_rc"] = r.returncode
        print(f"  [Vulk bench FAILED rc={r.returncode}] {r.stderr[-400:]}", flush=True)

    # 1C. Live llama-server ROCm 10.0 on exact 15-Prompt Hard Cold Normal Suite (T=1.0)
    print("\n================ PART 1C: llama-server b13507-rocm-10.0 LIVE 15-PROMPT ================", flush=True)
    of = open(OUT / "llama_srv_rocm.out", "w", encoding="utf-8")
    ef = open(OUT / "llama_srv_rocm.err", "w", encoding="utf-8")
    cmd_rs = [LLAMA_ROCM_SRV, "-m", MODEL, "--alias", "muse-glimmer-1.5-30b", "-ngl", "99", "-fa", "on",
              "--jinja", "-c", "65536", "-np", "1", "--host", "127.0.0.1", "--port", "8089"]
    p = subprocess.Popen(cmd_rs, env=env_r, stdout=of, stderr=ef)
    try:
        bt = wait_health(8089, 180, p)
        print(f"  llama-server ROCm ready in {bt}s", flush=True)
        res["rocm"]["live_15prompt_t1"] = run_15prompt_against_url("http://127.0.0.1:8089", "muse-glimmer-1.5-30b", "llama_rocm_15p", max_tokens=512, temperature=1.0)
    finally:
        p.terminate()
        try: p.wait(timeout=15)
        except Exception: p.kill()
        of.close(); ef.close()
        time.sleep(3)

    # 1D. Live llama-server Vulkan on exact 15-Prompt Hard Cold Normal Suite (T=1.0)
    print("\n================ PART 1D: llama-server b13507-vulkan LIVE 15-PROMPT ================", flush=True)
    of = open(OUT / "llama_srv_vulk.out", "w", encoding="utf-8")
    ef = open(OUT / "llama_srv_vulk.err", "w", encoding="utf-8")
    cmd_vs = [LLAMA_VULK_SRV, "-m", MODEL, "--device", "Vulkan1", "--alias", "muse-glimmer-1.5-30b", "-ngl", "99", "-fa", "on",
              "--jinja", "-c", "65536", "-np", "1", "--host", "127.0.0.1", "--port", "8089"]
    p = subprocess.Popen(cmd_vs, stdout=of, stderr=ef)
    try:
        bt = wait_health(8089, 180, p)
        print(f"  llama-server Vulkan ready in {bt}s", flush=True)
        res["vulkan"]["live_15prompt_t1"] = run_15prompt_against_url("http://127.0.0.1:8089", "muse-glimmer-1.5-30b", "llama_vulk_15p", max_tokens=512, temperature=1.0)
    finally:
        p.terminate()
        try: p.wait(timeout=15)
        except Exception: p.kill()
        of.close(); ef.close()
        time.sleep(3)

    (OUT / "llamacpp_comparison.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def make_solid_png_b64(w: int, h: int, rgb=(30, 140, 220)) -> str:
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def run_w83_full_publication_suite():
    print("\n================ PART 2: WAVE 83 CERT 3 FULL PUBLICATION SUITE (GPU 1 :8089) ================", flush=True)
    env = rocm_env_gpu1()
    env.update({
        "IE_KV_GROW": "0", "IE_EMBED_HOST": "0", "IE_SLAB_MB": "256", "IE_SNAP_HOST": "0",
        "IE_SINGLE_STREAM": "1", "IE_DF_GRAPH": "0", "IE_MG_GRAPH": "0",
        "IE_MG_GLOB_KV": "fp8", "IE_MG_BF16_ARENA": "0", "IE_L51_KV_SLICE": "1",
        "IE_Q4KW": "1", "IE_Q4KW_AM": "1", "IE_Q4KW_G256": "1", "IE_Q4KW_G256_AUTO_R": "1",
        "IE_Q4KW_SB": "1", "IE_Q4KW_T16_SB": "1", "IE_Q4KW_T16_SB_R32": "0",
        "IE_Q4KW_SK": "6", "IE_Q4KW_WDOWN_SK": "3", "IE_Q4KW_T64": "1", "IE_Q4KW_T128": "1",
        "IE_Q4KW_T64_R128": "0", "IE_Q4KW_IU4": "0", "IE_Q4KW_T32_SB_R32": "1", "IE_Q4KW_T128_R64": "0",
        "IE_Q3KW_T128": "1", "IE_Q4KW_WQKVG_R32": "0", "IE_QKN_HP": "1", "IE_MG_POST_FUSE": "1",
        "IE_MG_PN1WG": "4", "IE_PN1_NT": "1", "IE_PN1_PREFETCH_MB": "2", "IE_PN1_PREFETCH_MODE": "2",
        "IE_PN1_PREFETCH_KB": "1664", "IE_PN1_PREFETCH_GRID": "48", "IE_PN1_LORA": "1",
        "IE_ATTN_WO_PREFETCH": "1", "IE_MG_CAP_FUSE": "1", "IE_FA_MG": "1", "IE_FA_MG_BQ": "0",
        "IE_FA_MG_BQ24": "0", "IE_FA_MG_SPLITK": "1", "IE_FA_MG_SPLITK_BQ": "0", "IE_FA_MG_SWA_SK": "1",
        "IE_FA_MG_SPLITK_MIN": "512", "IE_SWA_NS_CAP": "0", "IE_SWA_NS16": "1", "IE_FA_MG_MT2_ALL": "0",
        "IE_L51_SKIP": "1", "IE_AL128_SB": "1", "IE_DF_SB": "1", "IE_SWIGLU_SB_FUSE": "1",
        "IE_MG_PF_COALESCE": "1", "IE_LORA_R1_Q8": "0", "IE_MG_HEAD_TOPK": "1", "IE_DF_HEAD_TOPK": "1",
        "IE_DF_FC_SK": "0", "IE_DF_T16_SB_R32": "0",
        "IE_DF_TURBO": "1", "IE_DF_CONV_Q8": "1", "IE_DFLASH_HEAD": "q4k",
        "IE_DF_DYN_HEAD": "1", "IE_DF_DYN_CAP": "4096", "IE_Q3KW_DF_FFN": "4", "IE_Q3KW_DF_MASK": "31",
        "IE_DF_SK": "1", "IE_DF_ATTN_F16_WG": "128", "IE_DFLASH_N": "31", "IE_VERIFY_MAX": "64",
        "IE_DF_TOPK": "32", "IE_DF_LSE": "0", "IE_DF_ADAPT_N": "1", "IE_DF_COND_TREE": "0",
        "IE_DF_SKIP_CHAIN_CPU": "1", "IE_DF_2PASS": "0", "IE_DF_2PASS_KEEP_N1": "0", "IE_DF_2PASS_GAIN": "0",
        "IE_DF_SOFTCAP": "0", "IE_DF_V3_COND2P": "0", "IE_DRAFT_VOCAB": MAP32K,
        "IE_DDTREE_SEL": "1", "IE_V3_SPINE_PLAN": "1", "IE_TREE_CAL": "1", "IE_TREE_B": "47",
        "IE_TREE_TEMP": "1.0", "IE_TREE_PMIN": "0.018", "IE_TREE_PMIN_TILE": "0.012",
        "IE_TREE_FLAT_TILE": "1", "IE_TREE_TILE_LOOKAHEAD": "0", "IE_TREE_SEL_GAINS": "0",
        "IE_DRAFT_NO_DBL_TOPP": "1", "IE_SESS_COND_OK": "1", "IE_SESS_CACHE_3G": "1",
        "IE_TREE_COST": "1", "IE_TREE_ADAPT_B": "0", "IE_TREE_TEMP_SCALE": "1.0",
        "IE_TREE_SIGMA": "0.85", "IE_TREE_STOCH": "1", "IE_SAM_MIX_LAM": "0.0", "IE_SAM_MIX_RAMP": "1",
        "IE_SAM_MAX_TEMP": "0.70", "IE_SAM_HI_TEMP_ML": "10", "IE_SAM_EVICT": "0",
        "IE_SAM_GRAFT_ML": "4", "IE_SAM_GRAFT_M1": "1", "IE_SAM_PRIOR_W": "1.2", "IE_ELASTIC_SAM": "1",
        "IE_SESS_CACHE": "2", "IE_CACHE_CKPT": "8", "IE_RAM_CACHE_GB": "8",
        "IE_RAM_RESERVE_GB": "4", "IE_DISK_PINNED_GB": "4", "IE_QUEST": "0", "IE_STREAM_PACE": "0",
    })
    of = open(OUT / "ie_w83_pub.out", "w", encoding="utf-8")
    ef = open(OUT / "ie_w83_pub.err", "w", encoding="utf-8")
    cmd = [IE_SRV, MODEL, "--backend", "gpu", "--hsaco", IE_HSACO, "--host", "127.0.0.1", "--port", "8089",
           "--name", "muse-glimmer-1.5-30b-uncensored", "--lora", LORA, "--dflash", DFLASH,
           "--mmproj", MMPROJ, "--ctx", "262144", "--chunk", "1024", "--queue", "32", "--effort", "medium"]
    p = subprocess.Popen(cmd, env=env, stdout=of, stderr=ef)
    res = {}
    url = "http://127.0.0.1:8089"
    try:
        bt = wait_health(8089, 240, p)
        res["cold_boot_s"] = bt
        print(f"  Wave 83 ie-serve ready in {bt}s", flush=True)

        # 2A. Vision latency (3 runs, 512x512 solid PNG)
        print("\n--- 2A. Vision Encoder Latency (512x512 PNG x 3) ---", flush=True)
        b64 = make_solid_png_b64(512, 512, (220, 40, 40))
        vis_ms = []
        for vi in range(3):
            t0 = time.time()
            req = urllib.request.Request(
                f"{url}/v1/chat/completions",
                data=json.dumps({
                    "model": "muse-glimmer-1.5-30b-uncensored",
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "Name the solid color in one word."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ]}],
                    "max_tokens": 32, "temperature": 0.0,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode())
            vis_ms.append(round((time.time() - t0) * 1000.0, 1))
        res["vision_e2e_ms"] = vis_ms
        print(f"  Vision 512x512 E2E ms: {vis_ms}", flush=True)

        # 2B. Multi-concurrency throughput (1, 2, 4 parallel chats)
        print("\n--- 2B. Multi-Concurrency Serving (1 / 2 / 4 Parallel Chats, T=1.0) ---", flush=True)
        conc_prompts = [
            "Write a complete Python implementation of a Red-Black tree with insert, search, and rotation helpers.",
            "Explain step by step how TCP congestion control (CUBIC and BBR) behaves under packet loss and high BDP.",
            "Write a clean C11 lock-free ring buffer (SPSC) using stdatomic.h with acquire/release ordering.",
            "Write an essay explaining why memory bandwidth dominates autoregressive transformer decode on modern GPUs.",
        ]
        def fire_one(pr):
            t0 = time.time()
            req = urllib.request.Request(
                f"{url}/v1/chat/completions",
                data=json.dumps({"model": "muse-glimmer-1.5-30b-uncensored", "messages": [{"role": "user", "content": pr}],
                                 "max_tokens": 384, "temperature": 1.0}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            return int(d.get("usage", {}).get("completion_tokens", 0)), time.time() - t0

        conc = {}
        for nc in (1, 2, 4):
            t0 = time.time()
            with concurrent.futures.ThreadPoolExecutor(max_workers=nc) as ex:
                outs = list(ex.map(fire_one, conc_prompts[:nc]))
            wall = time.time() - t0
            tot_t = sum(x[0] for x in outs)
            agg_tps = round(tot_t / max(wall, 1e-6), 1)
            per_slot = [round(x[0] / max(x[1], 1e-6), 1) for x in outs]
            conc[str(nc)] = {"concurrency": nc, "total_tokens": tot_t, "wall_s": round(wall, 2),
                             "agg_tps": agg_tps, "per_slot_tps": per_slot}
            print(f"  concurrency={nc}: agg={agg_tps:6.1f} tok/s | per_slot={per_slot} ({tot_t} tok / {wall:.2f}s)", flush=True)
        res["multi_concurrency"] = conc

        # 2C. Full GSM8K 100/100 (T=1.0)
        print("\n--- 2C. Full GSM8K 100/100 (T=1.0) ---", flush=True)
        res["gsm8k_100"] = ob.run_gsm8k(url, limit=100)
        (OUT / "w83_publication_quality.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

        # 2D. Full HumanEval 164/164 (T=1.0)
        print("\n--- 2D. Full HumanEval 164/164 (T=1.0) ---", flush=True)
        res["humaneval_164"] = ob.run_humaneval(url, limit=164)
        (OUT / "w83_publication_quality.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

        # 2E. Expanded BFCL v3 (400 stratified items across all 5 categories, 0/0 JSON/leak check)
        print("\n--- 2E. Expanded BFCL v3 (400 items) ---", flush=True)
        res["bfcl_v3_400"] = ob.run_bfcl_v3(url, {"simple": 100, "multiple": 80, "parallel": 80, "parallel_multiple": 80, "irrelevance": 60})
        (OUT / "w83_publication_quality.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    finally:
        p.terminate()
        try: p.wait(timeout=15)
        except Exception: p.kill()
        of.close(); ef.close()
        time.sleep(2)

    print("\n=== WAVE 84 PUBLICATION BENCHMARK SUITE COMPLETE ===", flush=True)
    return res


def main():
    t0 = time.time()
    lc = run_llama_cpp_benchmarks()
    pub = run_w83_full_publication_suite()
    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "llamacpp": lc,
        "w83_full": {
            "cold_boot_s": pub.get("cold_boot_s"),
            "vision_e2e_ms": pub.get("vision_e2e_ms"),
            "multi_concurrency": pub.get("multi_concurrency"),
            "gsm8k_100": {k: pub["gsm8k_100"][k] for k in ("passed", "total", "acc", "median_tps") if k in pub.get("gsm8k_100", {})},
            "humaneval_164": {k: pub["humaneval_164"][k] for k in ("passed", "total", "acc", "median_tps") if k in pub.get("humaneval_164", {})},
            "bfcl_v3_400": {k: pub["bfcl_v3_400"][k] for k in ("overall_acc", "total_pass", "total_n", "invalid_json", "raw_leaks") if k in pub.get("bfcl_v3_400", {})},
        },
    }
    (OUT / "publication_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["w83_full"], indent=2), flush=True)


if __name__ == "__main__":
    main()
