#!/usr/bin/env python3
"""Wave 81+ Kernel & Host Builder with strict 39/39 Zero-Spill ELF Gate."""
import argparse, os, re, shutil, subprocess, sys, time

ENGINE = r"C:\Users\Windows 11\.gemini\antigravity\scratch\rdna4-muse-glimmer\engine"
LLVM_BIN = r"E:\Metacortex\runtime\kev-gpu\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin"
AMDCLANG = os.path.join(LLVM_BIN, "amdclang.exe")
LLD = os.path.join(LLVM_BIN, "ld.lld.exe")
READELF = os.path.join(LLVM_BIN, "llvm-readelf.exe")

HOST_CC = shutil.which("clang") or shutil.which("gcc")
if not HOST_CC:
    for cand in [r"C:\msys64\ucrt64\bin\clang.exe", r"C:\msys64\mingw64\bin\gcc.exe", r"C:\Program Files\LLVM\bin\clang.exe"]:
        if os.path.exists(cand):
            HOST_CC = cand
            break

CHECK_KERNELS = [
    "ie_gemm_q4kw_g256_t16_sb", "ie_gemm_q4kw_g256_t16_sb_r32", "ie_gemm_q4kw_g256_t16_sb_swiglu", "ie_gemm_q4kw_g256_t16_sb_sk",
    "ie_gemm_q4kw_g256_t32_sb", "ie_gemm_q4kw_g256_t32_sb_r32", "ie_gemm_q4kw_g256_t32_sb_swiglu", "ie_gemm_q4kw_g256_t32_sb_sk",
    "ie_gemm_q4kw_g256_t48_sb", "ie_gemm_q4kw_g256_t48_sb_swiglu", "ie_gemm_q4kw_g256_t48_sb_sk",
    "ie_gemm_q4kw_g256_t64_sb", "ie_gemm_q4kw_g256_t64_sb_swiglu",
    "ie_gemm_q4kw_g256_t128_sb", "ie_gemm_q4kw_g256_t128_sb_swiglu",
    "ie_lm_head_q4kw_g256_t16_sb_topk", "ie_lm_head_q4kw_g256_t32_sb_topk",
    "ie_mg_post_add_prenorm_q8_1wg_sb",
    "ie_gemm_q3kw_g256_t16_sb_swiglu", "ie_gemm_q3kw_g256_t32_sb_swiglu",
    "ie_gemm_q3kw_g256_t16_r32_sb_sk", "ie_gemm_q3kw_g256_t32_sb_sk", "ie_gemm_q3kw_g256_t32_r32_sb_sk",
    "ie_gemm_q3kw_g256_t48_sb_swiglu", "ie_gemm_q3kw_g256_t128_sb_swiglu",
    "ie_gemm_split_q3q4_t16_sb_sk", "ie_gemm_split_q3q4_t32_sb_sk", "ie_gemm_split_q3q4_t48_sb_sk", "ie_gemm_split_q3q4_t128_sb",
    "ie_requant_sb256",
    "ie_attn_fa_mg_hd128_bq32",
    "ie_qkn_rope_kv_mg_hp", "ie_qkn_rope_kv_mg_hp_gfp8",
    "ie_attn_fa_mg_hd128_gfp8", "ie_attn_fa_mg_hd128_bq16_gfp8", "ie_attn_fa_mg_hd128_bq32_gfp8",
    "ie_attn_fa_mg_hd128_bq16_splitk_gfp8", "ie_attn_fa_mg_hd128_bq32_splitk_gfp8",
    "ie_attn_mg_split_tail_merge",
]

def run(cmd, desc):
    t0 = time.time()
    print(f"=== {desc} ===", flush=True)
    r = subprocess.run(cmd, cwd=ENGINE)
    dt = time.time() - t0
    print(f"  -> exit={r.returncode} ({dt:.1f}s)", flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="w81b")
    ap.add_argument("--extra-check", action="append", default=[])
    ap.add_argument("--host", action="store_true")
    ap.add_argument("--host-only", action="store_true")
    args = ap.parse_args()
    os.chdir(ENGINE)

    if not args.host_only:
        ll_tmp = os.path.join(ENGINE, "build", f"ie_kernels_{args.tag}.ll.tmp")
        ll_out = os.path.join(ENGINE, "build", f"ie_kernels_{args.tag}.ll")
        obj_out = os.path.join(ENGINE, "build", f"ie_kernels_{args.tag}.o")
        hsaco_out = os.path.join(ENGINE, "build", f"ie_kernels_{args.tag}.hsaco")

        run([
            AMDCLANG, "-x", "c", "-std=c11", "-Wall", "-Wextra",
            "--target=amdgcn-amd-amdhsa", "-mcpu=gfx1201", "-nogpulib", "-O3",
            "-Ibuild", "-S", "-emit-llvm", "-o", ll_tmp, "kernels/ie_kernels.c"
        ], f"Frontend C -> LLVM IR ({args.tag})")

        with open(ll_tmp, "r", encoding="utf-8") as f:
            lines = f.readlines()
        out_lines = []
        for ln in lines:
            if "amdgpu-flat-work-group-size" not in ln and re.match(r'^attributes #\d+ = \{.*"target-cpu"', ln):
                ln = ln.replace('"target-cpu"', '"amdgpu-flat-work-group-size"="256,256" "target-cpu"', 1)
            out_lines.append(ln)
        with open(ll_out, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(out_lines)
        os.remove(ll_tmp)

        run([AMDCLANG, "-nogpulib", "--target=amdgcn-amd-amdhsa", "-mcpu=gfx1201", "-O3", "-c", "-o", obj_out, ll_out],
            f"Backend LLVM IR -> gfx1201 Obj ({args.tag})")
        run([LLD, "-shared", "-o", hsaco_out, obj_out], f"Link HSACO ({hsaco_out})")

        r = subprocess.run([READELF, "-n", hsaco_out], capture_output=True, text=True, check=True)
        blocks = re.split(r'\n  - \.', r.stdout)
        info = {}
        for blk in blocks[1:]:
            mn = re.search(r'\.name:\s+(\S+)', blk)
            if not mn:
                continue
            nm = mn.group(1)
            def gi(pat):
                m = re.search(pat, blk)
                return int(m.group(1)) if m else -1
            info[nm] = (gi(r'\.vgpr_count:\s+(\d+)'), gi(r'\.vgpr_spill_count:\s+(\d+)'),
                        gi(r'\.private_segment_fixed_size:\s+(\d+)'), gi(r'\.group_segment_fixed_size:\s+(\d+)'))

        checks = CHECK_KERNELS + args.extra_check
        bad = 0
        for k in checks:
            if k not in info:
                print(f"  MISSING: {k}")
                bad += 1
                continue
            vg, sp, priv, lds = info[k]
            flag = "OK" if (sp == 0 and priv == 0) else "FAIL_SPILL"
            if flag != "OK":
                bad += 1
            if k in ("ie_gemm_q4kw_g256_t128_sb", "ie_gemm_q4kw_g256_t128_sb_swiglu",
                     "ie_attn_fa_mg_hd128_bq32_gfp8", "ie_attn_fa_mg_hd128_bq32_splitk_gfp8",
                     "ie_attn_fa_mg_hd128_gfp8", "ie_attn_fa_mg_hd128_bq16_gfp8") or k in args.extra_check or flag != "OK":
                print(f"  {k:44s} vgpr={vg:3d} sp={sp} priv={priv} lds={lds:5d} [{flag}]")
        print(f"=== ELF GATE: {len(checks)-bad}/{len(checks)} zero-spill ===", flush=True)
        if bad:
            sys.exit(2)

    if args.host or args.host_only:
        srcs_common = ["src/model.c", "src/gguf.c", "src/tok.c", "src/gen.c", "src/hip.c", "src/cpu.c", "src/vision.c", "src/quant.c", "src/graph.c", "src/sam.c"]
        # Use existing build_w79 host logic if needed
        w79_b = r"E:\AI\muse-glimmer-hillclimb\w79\build_w79.py"
        if os.path.exists(w79_b):
            print("Note: use build_w79.py pattern for host builds", flush=True)

if __name__ == "__main__":
    main()
