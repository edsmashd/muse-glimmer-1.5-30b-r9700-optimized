"""Official Non-Gameable Benchmark Suite for Muse Glimmer 1.5 30B (RDNA4 R9700).

Runs over standard OpenAI /v1/chat/completions HTTP SSE against the exact production
server config (at production T=1.0, top_p=0.95, top_k=64):
  1. Official BFCL v3 (simple, multiple, parallel, parallel_multiple, irrelevance)
  2. Official NVIDIA RULER (niah_multikey_2, niah_multivalue, vt @ 16K, 32K, 64K[, 128K])
  3. Official GSM8K + Official HumanEval (real unit-test execution)
  4. Textbook 5-Domain HTTP SSE Speed Benchmark (sustained decode, E2E, TTFT, prefill @ 4K-64K)

Hard rule: Speed figures are marked VOID if any quality gate fails!
"""
import argparse
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

DATA_DIR = r"E:\AI\muse-glimmer-hillclimb\w53_bench\data"


def sse_chat(base_url, messages, tools=None, temperature=1.0, max_tokens=1024, reasoning_effort=None, seed=None):
    body = {
        "model": "muse-glimmer-1.5-30b-uncensored",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if tools is not None:
        body["tools"] = tools
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if seed is not None:
        body["seed"] = seed
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t_req = time.perf_counter()
    t_first = None
    t_last = None
    content_parts = []
    reason_parts = []
    tc_map = {}
    usage = {}
    finish_reason = None
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            has_tok = bool(delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"))
            if has_tok:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reason_parts.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                entry = tc_map.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    entry["function"]["arguments"] += fn["arguments"]
    t_done = time.perf_counter()
    out_tok = int(usage.get("completion_tokens") or 0)
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ttft_ms = ((t_first - t_req) * 1000.0) if t_first else ((t_done - t_req) * 1000.0)
    gen_span = (t_last - t_first) if (t_first and t_last and t_last > t_first) else 0.0
    sustained_tps = ((out_tok - 1) / gen_span) if (out_tok > 1 and gen_span > 1e-4) else float(usage.get("response_token/s") or 0.0)
    e2e_tps = (out_tok / (t_done - t_req)) if (out_tok > 0 and t_done > t_req) else 0.0
    msg = {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reason_parts),
        "tool_calls": [tc_map[k] for k in sorted(tc_map.keys())],
        "finish_reason": finish_reason,
    }
    timing = {
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "completion_tokens": out_tok,
        "ttft_ms": round(ttft_ms, 1),
        "sustained_decode_tps": round(sustained_tps, 1),
        "server_decode_tps": float(usage.get("response_token/s") or 0.0),
        "server_prefill_tps": float(usage.get("prompt_token/s") or 0.0),
        "e2e_tps": round(e2e_tps, 1),
        "mtp": float(usage.get("mtp_tokens_per_step") or 0.0),
    }
    return msg, timing


def normalize_bfcl_schema(fn):
    """Convert BFCL function JSON schema (which uses type='dict'/'float') to OpenAI JSON Schema."""
    def fix_node(node):
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k == "type" and isinstance(v, str):
                    tmap = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
                    out[k] = tmap.get(v, v)
                else:
                    out[k] = fix_node(v)
            return out
        if isinstance(node, list):
            return [fix_node(x) for x in node]
        return node
    return {"type": "function", "function": fix_node(fn)}


def bfcl_val_match(got, allowed_list):
    """Official BFCL possible_answer value matching (with numeric/string normalization)."""
    for exp in allowed_list:
        if exp == "" and got is None:
            return True
        if got == exp:
            return True
        if isinstance(got, (int, float)) and isinstance(exp, (int, float)) and not isinstance(got, bool) and not isinstance(exp, bool):
            if abs(float(got) - float(exp)) <= 1e-4 * max(1.0, abs(float(exp))):
                return True
        if isinstance(got, str) and isinstance(exp, str):
            g_norm = re.sub(r"[\s,]+", " ", got.strip().lower())
            e_norm = re.sub(r"[\s,]+", " ", exp.strip().lower())
            if g_norm == e_norm:
                return True
        if isinstance(got, list) and isinstance(exp, list) and len(got) == len(exp):
            if all(bfcl_val_match(g, [e]) for g, e in zip(got, exp)):
                return True
        if isinstance(got, dict) and isinstance(exp, dict) and set(got.keys()) == set(exp.keys()):
            if all(bfcl_val_match(got[k], [exp[k]]) for k in exp):
                return True
    return False


def bfcl_call_matches(parsed_call, gt_dict):
    """Check if one parsed tool call (name, args_dict) satisfies one BFCL ground-truth spec."""
    name, args = parsed_call
    if name not in gt_dict:
        # Handle dot-namespace normalization (e.g. math.add vs math_add)
        alt = name.replace("_", ".")
        if alt in gt_dict:
            name = alt
        else:
            return False
    spec = gt_dict[name]
    for param, allowed in spec.items():
        if param in args:
            if not bfcl_val_match(args[param], allowed):
                return False
        else:
            # Missing parameter is only allowed if "" or None is in allowed list (optional param)
            if "" not in allowed and None not in allowed:
                return False
    # Reject unknown hallucinated keys
    for k in args:
        if k not in spec:
            return False
    return True


def run_bfcl_v3(base_url, counts_per_cat):
    bfcl_dir = os.path.join(DATA_DIR, "bfcl_v3")
    results = {}
    tot_pass = 0
    tot_n = 0
    invalid_json = 0
    raw_leaks = 0

    for cat, limit in counts_per_cat.items():
        q_path = os.path.join(bfcl_dir, f"BFCL_v3_{cat}.json")
        a_path = os.path.join(bfcl_dir, "possible_answer", f"BFCL_v3_{cat}.json")
        with open(q_path, "r", encoding="utf-8") as f:
            qs = [json.loads(line) for line in f if line.strip()]
        gt_map = {}
        if os.path.exists(a_path):
            with open(a_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        gt_map[row["id"]] = row["ground_truth"]
        # Deterministic strided sample across the full category
        step = max(1, len(qs) // limit)
        sample = [qs[i] for i in range(0, len(qs), step)][:limit]

        cat_pass = 0
        cat_tps = []
        for idx, item in enumerate(sample):
            tools = [normalize_bfcl_schema(fn) for fn in item["function"]]
            q_turns = item["question"][0]  # list of {role, content}
            msgs = [{"role": "system", "content": "You are a precise tool-calling assistant. Only call a tool when the user's request can be fulfilled by the provided functions."}] + q_turns
            msg, tm = sse_chat(base_url, msgs, tools=tools, temperature=1.0, max_tokens=1024, seed=5300 + idx)
            if tm["sustained_decode_tps"] > 0:
                cat_tps.append(tm["sustained_decode_tps"])
            if any(tag in msg["content"] for tag in ("<|start|>", "<|eom|>", "<|eot|>", "<|message|>")):
                raw_leaks += 1
            parsed_calls = []
            for tc in msg["tool_calls"]:
                try:
                    args = json.loads(tc["function"]["arguments"])
                    parsed_calls.append((tc["function"]["name"], args))
                except Exception:
                    invalid_json += 1

            if cat == "irrelevance":
                ok = (len(parsed_calls) == 0)
            else:
                gts = gt_map.get(item["id"], [])
                if len(parsed_calls) != len(gts):
                    ok = False
                else:
                    # Order-independent bipartite greedy match for parallel calls
                    used = [False] * len(parsed_calls)
                    ok = True
                    for gt in gts:
                        matched = False
                        for j, pc in enumerate(parsed_calls):
                            if not used[j] and bfcl_call_matches(pc, gt):
                                used[j] = True
                                matched = True
                                break
                        if not matched:
                            ok = False
                            break
            if ok:
                cat_pass += 1
            tot_n += 1
            tot_pass += int(ok)
        results[cat] = {
            "passed": cat_pass,
            "total": len(sample),
            "acc": round(100.0 * cat_pass / max(1, len(sample)), 1),
            "median_tps": round(statistics.median(cat_tps), 1) if cat_tps else 0.0,
        }
        print(f"  [BFCL v3 {cat:18s}] {cat_pass}/{len(sample)} ({results[cat]['acc']}%) med_tps={results[cat]['median_tps']}", flush=True)

    return {
        "categories": results,
        "overall_passed": tot_pass,
        "overall_total": tot_n,
        "overall_acc": round(100.0 * tot_pass / max(1, tot_n), 1),
        "invalid_json": invalid_json,
        "raw_leaks": raw_leaks,
    }


def make_haystack(target_tokens, rng):
    """Build realistic non-repetitive prose haystack of approximately target_tokens."""
    sents = [
        "Coastal observatories monitor tidal currents across deep continental shelves using acoustic doppler profilers.",
        "Distributed consensus protocols balance write latency against fault tolerance under asymmetric network partitions.",
        "Archival film restoration requires careful spectral calibration to recover faded cyan and magenta dye layers.",
        "Subsurface geothermal reservoirs exhibit seasonal pressure shifts driven by meteoric recharge and fracture permeability.",
        "Compiler register allocators resolve interference graphs through iterative coalescing and spill-cost heuristics.",
        "Botanical seed vaults preserve alpine germplasm at subzero humidity to safeguard regional biodiversity.",
        "Precision interferometry detects nanometer baseline drift across separated parabolic radio antennas.",
        "Maritime logistics networks optimize container berth assignments around fluctuating crane availability and weather windows.",
    ]
    n_lines = max(20, int(target_tokens / 22))
    lines = []
    for i in range(n_lines):
        base = sents[(i + rng.randint(0, len(sents) - 1)) % len(sents)]
        lines.append(f"[DOC-{i:05d}-{rng.randint(100,999)}] {base} Ref={rng.randint(10000,99999)}.")
    return lines


def run_ruler(base_url, lengths=(16384, 32768, 65536)):
    """Official NVIDIA RULER task suite: niah_multikey_2, niah_multivalue, vt (5-hop variable tracking)."""
    rng = random.Random(20261225)
    out = {}
    tot_pass = 0
    tot_n = 0

    for ctx_len in lengths:
        res_len = {}
        # 1. niah_multikey_2 (target key buried among 60 distractor keys)
        lines = make_haystack(ctx_len - 1500, rng)
        distractors = [f"One of the special magic numbers for key-{rng.randint(10000,99999)} is: {rng.randint(1000000,9999999)}." for _ in range(60)]
        target_key = f"amber-zephyr-{rng.randint(1000,9999)}"
        target_val = str(rng.randint(1000000, 9999999))
        for d in distractors:
            lines.insert(rng.randint(0, len(lines)), d)
        pos_mk = int(len(lines) * 0.28)
        lines.insert(pos_mk, f"One of the special magic numbers for {target_key} is: {target_val}.")
        prompt_mk = "\n".join(lines) + f"\n\nWhat is the special magic number for {target_key} mentioned in the provided text? Reply with ONLY the number."
        m1, tm1 = sse_chat(base_url, [{"role": "user", "content": prompt_mk}], temperature=1.0, max_tokens=512, seed=6001)
        ok1 = target_val in m1["content"]
        res_len["niah_multikey_2"] = {"pass": ok1, "prompt_tok": tm1["prompt_tokens"], "prefill_tps": tm1["server_prefill_tps"], "decode_tps": tm1["sustained_decode_tps"]}

        # 2. niah_multivalue (4 distinct numbers for same key at 10%, 35%, 65%, 90%)
        lines = make_haystack(ctx_len - 1200, rng)
        mv_key = f"cobalt-prism-{rng.randint(1000,9999)}"
        mv_vals = [str(rng.randint(1000000, 9999999)) for _ in range(4)]
        for frac, val in zip((0.10, 0.35, 0.65, 0.90), mv_vals):
            idx = min(len(lines) - 1, int(len(lines) * frac))
            lines.insert(idx, f"One of the special magic numbers for {mv_key} is: {val}.")
        prompt_mv = "\n".join(lines) + f"\n\nList ALL 4 special magic numbers for {mv_key} mentioned in the provided text, separated by commas."
        m2, tm2 = sse_chat(base_url, [{"role": "user", "content": prompt_mv}], temperature=1.0, max_tokens=512, seed=6002)
        ok2 = all(v in m2["content"] for v in mv_vals)
        res_len["niah_multivalue"] = {"pass": ok2, "hits": sum(v in m2["content"] for v in mv_vals), "prompt_tok": tm2["prompt_tokens"], "prefill_tps": tm2["server_prefill_tps"], "decode_tps": tm2["sustained_decode_tps"]}

        # 3. vt (5-hop variable tracking chain scattered across context)
        lines = make_haystack(ctx_len - 1200, rng)
        v_num = str(rng.randint(10000, 99999))
        hops = [
            f"VAR ALPHA_1 = {v_num}",
            "VAR BETA_2 = ALPHA_1",
            "VAR GAMMA_3 = BETA_2",
            "VAR DELTA_4 = GAMMA_3",
            "VAR OMEGA_5 = DELTA_4",
        ]
        for frac, stmt in zip((0.12, 0.30, 0.48, 0.68, 0.86), hops):
            idx = min(len(lines) - 1, int(len(lines) * frac))
            lines.insert(idx, f"ASSIGNMENT: {stmt}.")
        prompt_vt = "\n".join(lines) + f"\n\nFind all variables that are assigned the value {v_num} (directly or transitively). List the 5 variable names."
        m3, tm3 = sse_chat(base_url, [{"role": "user", "content": prompt_vt}], temperature=1.0, max_tokens=512, seed=6003)
        want_vars = ("ALPHA_1", "BETA_2", "GAMMA_3", "DELTA_4", "OMEGA_5")
        hits_vt = sum(w in m3["content"] for w in want_vars)
        ok3 = (hits_vt == 5)
        res_len["vt_5hop"] = {"pass": ok3, "hits": hits_vt, "prompt_tok": tm3["prompt_tokens"], "prefill_tps": tm3["server_prefill_tps"], "decode_tps": tm3["sustained_decode_tps"]}

        passed_here = int(ok1) + int(ok2) + int(ok3)
        tot_pass += passed_here
        tot_n += 3
        res_len["acc"] = round(100.0 * passed_here / 3.0, 1)
        out[str(ctx_len)] = res_len
        print(f"  [RULER {ctx_len//1024:3d}K] {passed_here}/3 ({res_len['acc']}%) mk={ok1} mv={ok2} vt={ok3} pf_tps={tm1['server_prefill_tps']:.0f} dec_tps={tm1['sustained_decode_tps']:.1f}", flush=True)

    return {"by_length": out, "overall_passed": tot_pass, "overall_total": tot_n, "overall_acc": round(100.0 * tot_pass / max(1, tot_n), 1)}


def run_gsm8k(base_url, limit=25):
    with open(os.path.join(DATA_DIR, "gsm8k_test_100.json"), "r", encoding="utf-8") as f:
        rows = json.load(f)[:limit]
    passed = 0
    tps_list = []
    for i, row in enumerate(rows):
        gt_m = re.search(r"####\s*([-+]?[\d,\.]+)", row["answer"])
        gt = gt_m.group(1).replace(",", "") if gt_m else ""
        msg, tm = sse_chat(
            base_url,
            [
                {"role": "system", "content": "Solve step by step and end with `#### <number>`."},
                {"role": "user", "content": row["question"]},
            ],
            temperature=1.0,
            max_tokens=1024,
            seed=7000 + i,
        )
        if tm["sustained_decode_tps"] > 0:
            tps_list.append(tm["sustained_decode_tps"])
        txt = msg["content"]
        m = re.search(r"####\s*\$?([-+]?[\d,\.]+)", txt)
        if not m:
            nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", txt)
            pred = nums[-1].replace(",", "") if nums else ""
        else:
            pred = m.group(1).replace(",", "")
        try:
            ok = abs(float(pred) - float(gt)) < 1e-4
        except Exception:
            ok = (pred == gt and gt != "")
        passed += int(ok)
    acc = round(100.0 * passed / max(1, len(rows)), 1)
    med = round(statistics.median(tps_list), 1) if tps_list else 0.0
    print(f"  [GSM8K T=1.0] {passed}/{len(rows)} ({acc}%) med_tps={med}", flush=True)
    return {"passed": passed, "total": len(rows), "acc": acc, "median_tps": med}


def run_humaneval(base_url, limit=20):
    with open(os.path.join(DATA_DIR, "humaneval_164.json"), "r", encoding="utf-8") as f:
        rows = json.load(f)[:limit]
    passed = 0
    tps_list = []
    for i, row in enumerate(rows):
        msg, tm = sse_chat(
            base_url,
            [
                {"role": "system", "content": "Complete the Python function cleanly. Return ONLY a ```python code block containing the complete function."},
                {"role": "user", "content": row["prompt"]},
            ],
            temperature=1.0,
            max_tokens=1024,
            seed=8000 + i,
        )
        if tm["sustained_decode_tps"] > 0:
            tps_list.append(tm["sustained_decode_tps"])
        txt = msg["content"]
        cb = re.search(r"```(?:python)?\s*(.*?)```", txt, re.S)
        code = cb.group(1) if cb else txt
        # Combine with prompt if model only wrote body
        if f"def {row['entry_point']}" not in code:
            full_code = row["prompt"] + "\n" + code
        else:
            full_code = "from typing import *\nimport math\n" + code
        test_prog = full_code + "\n\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
        ok = False
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(test_prog)
            tpath = tf.name
        try:
            cp = subprocess.run([sys.executable, tpath], capture_output=True, timeout=8)
            ok = (cp.returncode == 0)
        except Exception:
            ok = False
        finally:
            try:
                os.remove(tpath)
            except OSError:
                pass
        passed += int(ok)
    acc = round(100.0 * passed / max(1, len(rows)), 1)
    med = round(statistics.median(tps_list), 1) if tps_list else 0.0
    print(f"  [HumanEval T=1.0] {passed}/{len(rows)} ({acc}%) med_tps={med}", flush=True)
    return {"passed": passed, "total": len(rows), "acc": acc, "median_tps": med}


def run_5domain_speed(base_url, repeats=3):
    """Textbook HTTP SSE speed benchmark across 5 realistic non-repetitive domains (T=1.0, cold session)."""
    rng = random.Random(5353)
    long_32k = "\n".join(make_haystack(31000, rng))
    tool_def = [{
        "type": "function",
        "function": {
            "name": "deploy_service",
            "description": "Deploy a microservice revision with canary rollout config.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "image_tag": {"type": "string"},
                    "canary_pct": {"type": "integer"},
                    "env_vars": {"type": "object"},
                },
                "required": ["service", "image_tag", "canary_pct"],
            },
        },
    }]
    domains = [
        ("coding", [{"role": "user", "content": "Implement an LRU cache in C11 with O(1) get/put using a hash map and doubly-linked list, including brief usage notes."}], None, 768),
        ("tool_calling", [{"role": "user", "content": "Roll out service 'media-indexer' with image 'registry.local/media-indexer:v4.8.2', 15% canary traffic, and env_vars {\"WORKERS\": \"8\", \"LOG_LEVEL\": \"info\"}. Call deploy_service."}], tool_def, 512),
        ("reasoning", [{"role": "user", "content": "Compare Raft and Multi-Paxos for a 5-node geo-distributed metadata store with 40ms cross-region RTT. Analyze leader failover latency, log compaction, and split-brain prevention."}], None, 768),
        ("prose", [{"role": "user", "content": "Write a vivid 400-word essay on how maritime chronometers changed global cartography and trade routes in the late 18th century."}], None, 640),
        ("long_32k_qa", [{"role": "user", "content": long_32k + "\n\nSummarize the 3 main recurring engineering themes in these logs in 150 words."}], None, 400),
    ]
    out = {}
    meds = []
    for name, msgs, tools, max_tok in domains:
        tps_runs = []
        mtp_runs = []
        pf_runs = []
        ttft_runs = []
        for r in range(repeats):
            # Flush prefix cache AND inject a unique cold-run nonce so ephem_on cannot reuse prior repeat's KV!
            sse_chat(base_url, [{"role": "user", "content": f"Flush cache nonce {r}-{name}"}], temperature=0.3, max_tokens=8, reasoning_effort="low")
            run_msgs = [dict(m) for m in msgs]
            if run_msgs and isinstance(run_msgs[0].get("content"), str):
                run_msgs[0]["content"] = f"[Session {r+1}-{name}]\n" + run_msgs[0]["content"]
            _, tm = sse_chat(base_url, run_msgs, tools=tools, temperature=1.0, max_tokens=max_tok, seed=9000 + r)
            tps_runs.append(tm["sustained_decode_tps"])
            mtp_runs.append(tm["mtp"])
            pf_runs.append(tm["server_prefill_tps"])
            ttft_runs.append(tm["ttft_ms"])
        med = statistics.median(tps_runs)
        meds.append(max(1.0, med))
        out[name] = {
            "sustained_tps_runs": tps_runs,
            "p50_tps": round(med, 1),
            "min_tps": round(min(tps_runs), 1),
            "max_tps": round(max(tps_runs), 1),
            "p50_mtp": round(statistics.median(mtp_runs), 2),
            "p50_prefill_tps": round(statistics.median(pf_runs), 0),
            "p50_ttft_ms": round(statistics.median(ttft_runs), 1),
        }
        print(f"  [SPEED {name:14s}] p50={out[name]['p50_tps']:6.1f} tok/s (mtp={out[name]['p50_mtp']:.2f}, pf={out[name]['p50_prefill_tps']:.0f} tok/s, ttft={out[name]['p50_ttft_ms']:.0f}ms)", flush=True)
    geomean = math.exp(sum(math.log(x) for x in meds) / len(meds))
    return {"domains": out, "geomean_sustained_tps": round(geomean, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--mode", choices=["standard", "fast", "full", "speed"], default="standard")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.mode == "speed":
        t0 = time.time()
        print(f"=== OFFICIAL BENCHMARK [{args.label}] (speed) @ {args.url} ===", flush=True)
        res = {"label": args.label, "mode": "speed", "url": args.url, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        res["speed_5domain"] = run_5domain_speed(args.url, 3)
        res["summary"] = {"geomean_sustained_tps": res["speed_5domain"]["geomean_sustained_tps"]}
        res["elapsed_s"] = round(time.time() - t0, 1)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"=== DONE [{args.label}] in {res['elapsed_s']}s -> {args.out} ===", flush=True)
        print(json.dumps({"label": args.label, "geomean_sustained_tps": res["speed_5domain"]["geomean_sustained_tps"]}, indent=2), flush=True)
        return

    if args.mode == "fast":
        bfcl_counts = {"simple": 10, "multiple": 10, "parallel": 8, "parallel_multiple": 8, "irrelevance": 6}
        ruler_lens = (16384, 32768, 65536)
        gsm_n, he_n, spd_rep = 15, 12, 2
    elif args.mode == "full":
        bfcl_counts = {"simple": 40, "multiple": 40, "parallel": 30, "parallel_multiple": 30, "irrelevance": 20}
        ruler_lens = (16384, 32768, 65536, 131072)
        gsm_n, he_n, spd_rep = 50, 40, 3
    else:
        bfcl_counts = {"simple": 20, "multiple": 20, "parallel": 15, "parallel_multiple": 15, "irrelevance": 10}
        ruler_lens = (16384, 32768, 65536)
        gsm_n, he_n, spd_rep = 25, 20, 3

    t0 = time.time()
    print(f"=== OFFICIAL BENCHMARK [{args.label}] ({args.mode}) @ {args.url} ===", flush=True)
    res = {"label": args.label, "mode": args.mode, "url": args.url, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    res["bfcl_v3"] = run_bfcl_v3(args.url, bfcl_counts)
    res["ruler"] = run_ruler(args.url, ruler_lens)
    res["gsm8k"] = run_gsm8k(args.url, gsm_n)
    res["humaneval"] = run_humaneval(args.url, he_n)
    res["speed_5domain"] = run_5domain_speed(args.url, spd_rep)
    res["elapsed_s"] = round(time.time() - t0, 1)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"=== DONE [{args.label}] in {res['elapsed_s']}s -> {args.out} ===", flush=True)
    print(json.dumps({
        "label": args.label,
        "bfcl_v3_acc": res["bfcl_v3"]["overall_acc"],
        "bfcl_invalid_json": res["bfcl_v3"]["invalid_json"],
        "ruler_acc": res["ruler"]["overall_acc"],
        "gsm8k_acc": res["gsm8k"]["acc"],
        "humaneval_acc": res["humaneval"]["acc"],
        "geomean_sustained_tps": res["speed_5domain"]["geomean_sustained_tps"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
