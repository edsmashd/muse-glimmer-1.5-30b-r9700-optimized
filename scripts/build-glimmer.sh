#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

B=build
ARCH=gfx1201
LLVM_BIN=${LLVM_BIN:-E:/Metacortex/runtime/kev-gpu/Lib/site-packages/_rocm_sdk_core/lib/llvm/bin}
CLANG="$LLVM_BIN/amdclang.exe"
LINK="$LLVM_BIN/ld.lld.exe"
CC_WIN=${CC:-$(cygpath -w "$(command -v gcc)")}

GPU_CFLAGS="-x c -std=c11 -Wall -Wextra --target=amdgcn-amd-amdhsa -mcpu=$ARCH -nogpulib -O3"
SED_ATTR='/amdgpu-flat-work-group-size/! { /^attributes #[0-9]+ = \{.*"target-cpu"/ s/"target-cpu"/"amdgpu-flat-work-group-size"="256,256" "target-cpu"/; }'
HOST_CFLAGS="-std=c11 -O3 -march=native -mno-avx -Wall -Wextra -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64 -Wno-unused-function -I$B"

mkdir -p "$B"

if [ ! -f "$B/ie_mk_gen.h" ]; then
  echo "== $B/ie_mk_gen.h"
  MK_DECODE="ie_embed_q8,ie_embed_q4,ie_embed_f32,ie_rope_kv,ie_gemv_q4q8,ie_rmsnorm,ie_gemv_q4kq8,ie_gemv_q6kq8,ie_gemv_q8q8,ie_gemv_f32,ie_swiglu,ie_gdn1,ie_qkn_rope_kv,ie_attn_split,ie_attn_kv,ie_argmax,ie_copy_rows,ie_gemv_raw_q2k,ie_gemv_raw_iq2xxs,ie_gemv_raw_iq2xs,ie_gemv_raw_iq3xxs,ie_gemv_raw_iq1s,ie_gemv_raw_iq2s,ie_gemv_raw_iq1m,ie_gemv_raw_iq3s,ie_gemv_raw_q2k_tr,ie_gemv_raw_iq2xxs_tr,ie_gemv_raw_iq2xs_tr,ie_gemv_raw_iq3xxs_tr,ie_gemv_raw_iq1s_tr,ie_gemv_raw_iq2s_tr,ie_gemv_raw_iq1m_tr,ie_gemv_raw_iq3s_tr,ie_gemv_iq4xsq8"
  MK_FLINT="ie_embed_q8,ie_embed_q4,ie_embed_f32,ie_rmsnorm,ie_gemv_q4kq8,ie_gemv_q6kq8,ie_gemv_q8q8,ie_gemv_f32,ie_swiglu,ie_argmax,ie_copy_rows,ie_gemv_q5kq8,ie_gemv_iq4xsq8,ie_gexp,ie_moe_route,ie_moe_sum,ie_qkn_rope_kv2,ie_attn_sw"
  MK_FLINTL="$MK_FLINT,ie_attn_gq"
  MK_MTP="ie_embed_q8,ie_rmsnorm,ie_rmsnorm_t,ie_quant_q8,ie_swiglu,ie_gdn1,ie_qkn_rope_kv,ie_attn_split,ie_attn_split_t,ie_attn_kv,ie_argmax,ie_gemv_q4q8,ie_gemv_q4kq8,ie_gemv_q6kq8,ie_gemv_q8q8,ie_gemv_f32,ie_gemv_f32_t,ie_gemv_q4kq8_tr,ie_gemv_q6kq8_tr,ie_gemv_q8q8_tr,ie_copy_rows,ie_gemv_raw_q2k,ie_gemv_raw_iq2xxs,ie_gemv_raw_iq2xs,ie_gemv_raw_iq3xxs,ie_gemv_raw_iq1s,ie_gemv_raw_iq2s,ie_gemv_raw_iq1m,ie_gemv_raw_iq3s,ie_gemv_raw_q2k_tr,ie_gemv_raw_iq2xxs_tr,ie_gemv_raw_iq2xs_tr,ie_gemv_raw_iq3xxs_tr,ie_gemv_raw_iq1s_tr,ie_gemv_raw_iq2s_tr,ie_gemv_raw_iq1m_tr,ie_gemv_raw_iq3s_tr,ie_gemv_iq4xsq8"
  MK_INKLING="ie_embed_q8,ie_quant_q8,ie_gemv_q8q8,ie_gemv_q4kq8,ie_gemv_q6kq8,ie_gemv_f32,ie_add,ie_copy_rows,ie_kv_store,ie_gate,ie_moe_route,ie_logit_cap,ie_argmax,ie_inkling_rmsnorm_mt_r1,ie_inkling_attn_res_r1,ie_inkling_vclip_r1,ie_inkling_sconv_r1,ie_inkling_loop_gate_r1,ie_inkling_gemv_q8_small_r1,ie_inkling_gemv_q8_nb2_r1,ie_inkling_rel_attn_dec_r1,ie_inkling_gexp_raw_iq3xxs_r1,ie_inkling_gexp_raw_iq3xxs_r3,@ie_inkling_gexp_iq4nl_r1,ie_inkling_gexp_iq4nl_r3,ie_inkling_situ_r1,ie_inkling_moe_sum_r1,ie_inkling_lc_prenorm_q8_r2,ie_inkling_lc_wfg_gate_r2,ie_inkling_sconv_add_r2,ie_inkling_gate_q8_r2"
  MK_INKLING_VER="ie_gemv_q8q8_tr,@ie_gemv_q8q8_ts,@ie_gemv_q8q8_t,ie_gemv_q4kq8_tr,ie_gemv_q6kq8_tr,ie_kv_store_t,ie_sconv_ring_store,ie_moe_route,ie_copy_rows,ie_add_t,ie_logit_cap,ie_argmax,ie_inkling_embed_q8_batch_r2,ie_inkling_rmsnorm_mt_r1,ie_inkling_attn_res_r1,ie_inkling_vclip_r1,ie_inkling_sconv_r1,ie_inkling_sconv_add_r2,ie_inkling_sconv_hist_r4,ie_inkling_lc_prenorm_q8_r2,ie_inkling_lc_wfg_gate_r2,ie_inkling_rel_attn_ver_r4,ie_inkling_gate_q8_r2,ie_inkling_gemv_f32_router_ver_r4,ie_inkling_moe_sort_r1,ie_inkling_gexp_raw_iq3xxs_ver_r4,ie_inkling_gexp_iq4nl_ver_r4,ie_inkling_situ_r1,ie_inkling_moe_sum_r1"
  python tools/mk_gen.py kernels/ie_mk.c "$B/ie_mk_gen.h" \
    DECODE=$MK_DECODE MTP=$MK_MTP FLINT=$MK_FLINT FLINTL=$MK_FLINTL INKLING=$MK_INKLING INKLING_VER=$MK_INKLING_VER
fi

if [ "${1:-all}" = "all" ] || [ "${1:-all}" = "kernels" ]; then
  echo "== $B/ie_kernels.hsaco"
  "$CLANG" $GPU_CFLAGS -I$B -S -emit-llvm -o "$B/ie_kernels.ll.tmp" kernels/ie_kernels.c
  sed -E -e "$SED_ATTR" "$B/ie_kernels.ll.tmp" > "$B/ie_kernels.ll"
  rm -f "$B/ie_kernels.ll.tmp"
  "$CLANG" -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$ARCH -O3 -c -o "$B/ie_kernels.o" "$B/ie_kernels.ll"
  "$LINK" -shared -o "$B/ie_kernels.hsaco" "$B/ie_kernels.o"
fi

if [ "${1:-all}" = "kvq" ]; then
  echo "== $B/ie_kernels_q8.hsaco + $B/ie_kernels_q4.hsaco (parallel)"
  (
    "$CLANG" $GPU_CFLAGS -DIE_KV_Q8 -I$B -S -emit-llvm -o "$B/ie_kernels_q8.ll.tmp" kernels/ie_kernels.c
    sed -E -e "$SED_ATTR" "$B/ie_kernels_q8.ll.tmp" > "$B/ie_kernels_q8.ll"
    rm -f "$B/ie_kernels_q8.ll.tmp"
    "$CLANG" -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$ARCH -O3 -c -o "$B/ie_kernels_q8.o" "$B/ie_kernels_q8.ll"
    "$LINK" -shared -o "$B/ie_kernels_q8.hsaco" "$B/ie_kernels_q8.o"
  ) &
  P1=$!
  (
    "$CLANG" $GPU_CFLAGS -DIE_KV_Q4 -I$B -S -emit-llvm -o "$B/ie_kernels_q4.ll.tmp" kernels/ie_kernels.c
    sed -E -e "$SED_ATTR" "$B/ie_kernels_q4.ll.tmp" > "$B/ie_kernels_q4.ll"
    rm -f "$B/ie_kernels_q4.ll.tmp"
    "$CLANG" -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$ARCH -O3 -c -o "$B/ie_kernels_q4.o" "$B/ie_kernels_q4.ll"
    "$LINK" -shared -o "$B/ie_kernels_q4.hsaco" "$B/ie_kernels_q4.o"
  ) &
  P2=$!
  wait "$P1" "$P2"
  ls -lh "$B/ie_kernels_q8.hsaco" "$B/ie_kernels_q4.hsaco"
fi

if [ ! -f "$B/ie_inkling_kernels.hsaco" ] && [ "${1:-all}" = "all" ]; then
  echo "== $B/ie_inkling_kernels.hsaco"
  LLVM_BIN="$LLVM_BIN" sh tools/build-inkling-kernels.sh "$B/ie_inkling_kernels.hsaco"
fi

if [ "${1:-all}" = "all" ] || [ "${1:-all}" = "vision" ]; then
  echo "== $B/ie_vision_kernels.hsaco"
  "$CLANG" $GPU_CFLAGS -I$B -S -emit-llvm -o "$B/ie_vision_kernels.ll.tmp" kernels/ie_vision_kernels.c
  sed -E -e "$SED_ATTR" "$B/ie_vision_kernels.ll.tmp" > "$B/ie_vision_kernels.ll"
  rm -f "$B/ie_vision_kernels.ll.tmp"
  "$CLANG" -nogpulib --target=amdgcn-amd-amdhsa -mcpu=$ARCH -O3 -c -o "$B/ie_vision_kernels.o" "$B/ie_vision_kernels.ll"
  "$LINK" -shared -o "$B/ie_vision_kernels.hsaco" "$B/ie_vision_kernels.o"
fi

if [ "${1:-all}" = "all" ] || [ "${1:-all}" = "host" ]; then
  echo "== $B/ie-run.exe"
  HOST_SRC="src/common.c src/gguf.c src/model.c src/plan.c src/cpu.c src/hip.c src/gen.c prof/sm_profiler.c src/main.c"
  "$CC_WIN" $HOST_CFLAGS -o "$B/ie-run.exe" $HOST_SRC -lm
  echo "== $B/ie-serve.exe"
  SERVE_SRC="src/common.c src/gguf.c src/model.c src/plan.c src/cpu.c src/hip.c src/gen.c prof/sm_profiler.c src/tok.c src/json.c src/chat.c src/vision.c src/serve.c"
  "$CC_WIN" $HOST_CFLAGS -o "$B/ie-serve.exe" $SERVE_SRC -lm -lws2_32 -lpthread -lole32 -lwindowscodecs -luuid -static
fi

ls -lh "$B/ie_kernels.hsaco" "$B/ie-run.exe" "$B/ie-serve.exe"
