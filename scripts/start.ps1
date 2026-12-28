<#
.SYNOPSIS
One-click Windows R9700 launcher for Muse-Glimmer-1.5-30B Wave 83 Cert 3 (100% lossless 0.0000 KLD).
262,144 context (39 SWA FP16 + 13 Global FP8 E4M3 wmma_fp8), Vision, DFlash-W71, IE_TREE_SIGMA=0.85, 8 GB L2 RAM cache.
#>
param(
    [int]$Gpu = 0,
    [int]$Port = 8080,
    [int]$Ctx = 262144,
    [int]$Chunk = 1024,
    [int]$Queue = 32,
    [int]$RamCacheGb = 8,
    [string]$BindHost = "127.0.0.1",
    [string]$ModelDir = "",
    [string]$BinDir = "",
    [switch]$Aligned,
    [switch]$NoVision
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $ModelDir) { $ModelDir = Join-Path $RepoRoot "models" }
if (-not $BinDir) { $BinDir = Join-Path $RepoRoot "build\rdna4-bin" }

$env:HIP_VISIBLE_DEVICES = "$Gpu"
$env:ROCR_VISIBLE_DEVICES = "$Gpu"
$env:IE_DXGI_ADAPTER = "$Gpu"

# Certified Wave 83 lossless stack (0.0000 KLD, 39/39 zero VGPR spills)
$env:IE_KV_GROW = "0"
$env:IE_EMBED_HOST = "0"
$env:IE_SLAB_MB = "256"
$env:IE_SNAP_HOST = "0"
$env:IE_SINGLE_STREAM = "1"
$env:IE_DF_GRAPH = "0"
$env:IE_MG_GRAPH = "0"
$env:IE_MG_GLOB_KV = "fp8"
$env:IE_MG_BF16_ARENA = "0"
$env:IE_L51_KV_SLICE = "1"

$env:IE_Q4KW = "1"
$env:IE_Q4KW_AM = "1"
$env:IE_Q4KW_G256 = "1"
$env:IE_Q4KW_G256_AUTO_R = "1"
$env:IE_Q4KW_SB = "1"
$env:IE_Q4KW_T16_SB = "1"
$env:IE_Q4KW_T16_SB_R32 = "0"
$env:IE_Q4KW_SK = "6"
$env:IE_Q4KW_WDOWN_SK = "3"
$env:IE_Q4KW_T64 = "1"
$env:IE_Q4KW_T128 = "1"
$env:IE_Q4KW_T64_R128 = "0"
$env:IE_Q4KW_IU4 = "0"
$env:IE_Q4KW_T32_SB_R32 = "1"
$env:IE_Q4KW_T128_R64 = "0"
$env:IE_Q3KW_T128 = "1"
$env:IE_Q4KW_WQKVG_R32 = "0"

$env:IE_QKN_HP = "1"
$env:IE_MG_POST_FUSE = "1"
$env:IE_MG_PN1WG = "4"
$env:IE_PN1_NT = "1"
$env:IE_PN1_PREFETCH_MB = "2"
$env:IE_PN1_PREFETCH_MODE = "2"
$env:IE_PN1_PREFETCH_KB = "1664"
$env:IE_PN1_PREFETCH_GRID = "48"
$env:IE_PN1_LORA = "1"
$env:IE_ATTN_WO_PREFETCH = "1"
$env:IE_MG_CAP_FUSE = "1"
$env:IE_FA_MG = "1"
$env:IE_FA_MG_BQ = "0"
$env:IE_FA_MG_BQ24 = "0"
$env:IE_FA_MG_SPLITK = "1"
$env:IE_FA_MG_SPLITK_BQ = "0"
$env:IE_FA_MG_SWA_SK = "1"
$env:IE_FA_MG_SPLITK_MIN = "512"
$env:IE_SWA_NS_CAP = "0"
$env:IE_SWA_NS16 = "1"
$env:IE_FA_MG_MT2_ALL = "0"
$env:IE_L51_SKIP = "1"
$env:IE_AL128_SB = "1"
$env:IE_DF_SB = "1"
$env:IE_SWIGLU_SB_FUSE = "1"
$env:IE_MG_PF_COALESCE = "1"
$env:IE_LORA_R1_Q8 = "0"
$env:IE_MG_HEAD_TOPK = "1"
$env:IE_DF_HEAD_TOPK = "1"
$env:IE_DF_FC_SK = "0"
$env:IE_DF_T16_SB_R32 = "0"

# DFlash-W71 + 32K CPR Shortlist + Wave 83B Lossless Sequoia Tree (IE_TREE_SIGMA=0.85)
$env:IE_DF_TURBO = "1"
$env:IE_DF_CONV_Q8 = "1"
$env:IE_DFLASH_HEAD = "q4k"
$env:IE_DF_DYN_HEAD = "1"
$env:IE_DF_DYN_CAP = "4096"
$env:IE_Q3KW_DF_FFN = "4"
$env:IE_Q3KW_DF_MASK = "31"
$env:IE_DF_SK = "1"
$env:IE_DF_ATTN_F16_WG = "128"
$env:IE_DFLASH_N = "31"
$env:IE_VERIFY_MAX = "64"
$env:IE_DF_TOPK = "32"
$env:IE_DF_LSE = "0"
$env:IE_DF_ADAPT_N = "1"
$env:IE_DF_COND_TREE = "0"
$env:IE_DF_SKIP_CHAIN_CPU = "1"
$env:IE_DF_2PASS = "0"
$env:IE_DF_2PASS_KEEP_N1 = "0"
$env:IE_DF_2PASS_GAIN = "0"
$env:IE_DF_SOFTCAP = "0"
$env:IE_DF_V3_COND2P = "0"
$env:IE_DRAFT_VOCAB = (Join-Path $RepoRoot "shortlists\mg-map-32768-cpr.manifest.json")

$env:IE_DDTREE_SEL = "1"
$env:IE_V3_SPINE_PLAN = "1"
$env:IE_TREE_CAL = "1"
$env:IE_TREE_B = "47"
$env:IE_TREE_TEMP = "1.0"
$env:IE_TREE_PMIN = "0.018"
$env:IE_TREE_PMIN_TILE = "0.012"
$env:IE_TREE_FLAT_TILE = "1"
$env:IE_TREE_TILE_LOOKAHEAD = "0"
$env:IE_TREE_SEL_GAINS = "0"
$env:IE_DRAFT_NO_DBL_TOPP = "1"
$env:IE_SESS_COND_OK = "1"
$env:IE_SESS_CACHE_3G = "1"
$env:IE_TREE_COST = "1"
$env:IE_TREE_ADAPT_B = "0"
$env:IE_TREE_TEMP_SCALE = "1.0"
$env:IE_TREE_SIGMA = "0.85"
$env:IE_TREE_STOCH = "1"
$env:IE_SAM_MIX_LAM = "0.0"
$env:IE_SAM_MIX_RAMP = "1"
$env:IE_SAM_MAX_TEMP = "0.70"
$env:IE_SAM_HI_TEMP_ML = "10"
$env:IE_SAM_EVICT = "0"
$env:IE_SAM_GRAFT_ML = "4"
$env:IE_SAM_GRAFT_M1 = "1"
$env:IE_SAM_PRIOR_W = "1.2"
$env:IE_ELASTIC_SAM = "1"
$env:IE_SAM_RARE_GRAFT = "0"
$env:IE_SAM_RARE_W = "0"

# 262K exact attention + OOM-proof pinned DDR5 L2 RAM prefix cache
$env:IE_SESS_CACHE = "2"
$env:IE_CACHE_CKPT = "8"
$env:IE_RAM_CACHE_GB = "$RamCacheGb"
$env:IE_RAM_RESERVE_GB = "4"
$env:IE_DISK_PINNED_GB = "4"
$env:IE_QUEST = "0"
$env:IE_STREAM_PACE = "0"
$env:IE_SOCK_TIMEOUT = "120"

$Bin    = Join-Path $BinDir "ie-serve.exe"
$Hsaco  = Join-Path $BinDir "ie_kernels.hsaco"
$Model  = Join-Path $ModelDir "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
$Dflash = Join-Path $ModelDir "dflash-w71-g256-cq4.gguf"
$Lora   = Join-Path $ModelDir "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"
$Mmproj = Join-Path $ModelDir "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"

$Name = if ($Aligned) { "muse-glimmer-1.5-30b" } else { "muse-glimmer-1.5-30b-uncensored" }
$ArgsList = @(
    $Model, "--backend", "gpu", "--hsaco", $Hsaco,
    "--host", $BindHost, "--port", "$Port", "--name", $Name,
    "--dflash", $Dflash, "--ctx", "$Ctx", "--chunk", "$Chunk",
    "--queue", "$Queue", "--effort", "medium"
)
if (-not $Aligned -and (Test-Path $Lora)) { $ArgsList += @("--lora", $Lora) }
if (-not $NoVision -and (Test-Path $Mmproj)) { $ArgsList += @("--mmproj", $Mmproj) }

Write-Host "Starting Muse-Glimmer-1.5-30B Wave 83 Cert 3 ($Name) on http://${BindHost}:${Port}/v1 (GPU $Gpu, ctx=$Ctx)..." -ForegroundColor Cyan
& $Bin @ArgsList
