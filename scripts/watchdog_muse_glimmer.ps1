param(
  [int]$Port = 8080,
  [int]$Ctx = 262144,
  [int]$Chunk = 1024,
  [int]$Queue = 32,
  [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

# Single-instance guard so duplicate watchdogs never fight over GPU 0 / port 8080
$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, "Global\MuseGlimmer15_R9700_Watchdog_$Port", [ref]$createdNew)
if (-not $createdNew) {
  exit 0
}

$LogDir = "E:\AI\muse-glimmer-rdna4\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$WatchLog = Join-Path $LogDir "watchdog-$Port.log"

function Write-WatchLog([string]$msg) {
  $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
  Add-Content -Path $WatchLog -Value "[$ts] $msg" -ErrorAction SilentlyContinue
}

# ROCm runtime DLLs on PATH
$env:PATH = "E:\Metacortex\runtime\kev-gpu\Lib\site-packages\_rocm_sdk_libraries\bin;E:\Metacortex\runtime\kev-gpu\Lib\site-packages\_rocm_sdk_core\bin;" + $env:PATH

# Strict GPU 0 isolation (AMD Radeon AI PRO R9700, PCI 0000:1d:00.0)
$env:HIP_VISIBLE_DEVICES = "0"
$env:ROCR_VISIBLE_DEVICES = "0"
$env:IE_DXGI_ADAPTER = "0"

# Latest Certified Wave 83 Graduated Stack (100% Lossless 0.0000 KLD: Wave 81C-2 Global FP8 <6e-8 dead-tile skip + Wave 83B Sequoia IE_TREE_SIGMA=0.85 [100.35 tok/s 15-prompt T=1.0 geomean, Prose +8.4 tok/s] + Wave 78 FP8 13-Global KV [39 SWA exact FP16 + 13 Global OCP FP8 E4M3 wmma_fp8, -1.64 GB VRAM] + T=64 32.7ms Quarter-SB Verify + W79 Measured Silicon Verify Cost Curve tr_vc_mg[64] + IE_Q4KW_T64_R128=0 + IE_MG_BF16_ARENA=0 + IE_MG_HEAD_TOPK=1 + NVMe DFlash-W71 Pure T=1.0 Zero-Tool + 262,144 ctx + Vision + OOM-Proof L2 RAM 8GB; Cert 3 CERTIFIED=True: G0-G9+Vision 100%, G9 L2 840ms=9.0x, RULER 16K-227K 15/15 100%, BFCL v3 90.0% 0/0 JSON/leak, GSM8K 96.0%, HumanEval 87.5%, 39/39 0 VGPR spills)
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

# W71/W72 DFlash-2 + DDTree + Elastic/Rare SAM + WREC + 32K CPR Draft Vocab + 3-Gram Session Backoff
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
$env:IE_DRAFT_VOCAB = "E:\AI\muse-glimmer-rdna4\shortlists\mg-map-32768-cpr.manifest.json"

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

# 256K Exact Global Attention (IE_QUEST=0) + Per-Request Scoped Session Cache + Wave 64C/66 OOM-Proof Pinned DDR5 L2 RAM Cache + Streaming
$env:IE_SESS_CACHE = "2"
$env:IE_CACHE_CKPT = "8"
$env:IE_RAM_CACHE_GB = "8"
$env:IE_RAM_RESERVE_GB = "4"
$env:IE_DISK_PINNED_GB = "4"
$env:IE_QUEST = "0"
$env:IE_STREAM_PACE = "0"
$env:IE_SOCK_TIMEOUT = "120"

$Bin    = "E:\AI\muse-glimmer-rdna4\bin\ie-serve.exe"
$Hsaco  = "E:\AI\muse-glimmer-rdna4\bin\ie_kernels.hsaco"
$Model  = "E:\AI\models\gguf\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
$Lora   = "E:\AI\models\gguf\Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"
$Dflash = "E:\AI\muse-glimmer-rdna4\bin\dflash-w71-g256-cq4.gguf"
$Mmproj = "E:\AI\models\gguf\Muse-Glimmer-1.5-30B-GGUF\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"

$ArgList = @(
  $Model,
  "--backend", "gpu",
  "--hsaco", $Hsaco,
  "--host", $BindHost,
  "--port", "$Port",
  "--name", "muse-glimmer-1.5-30b-uncensored",
  "--lora", $Lora,
  "--dflash", $Dflash,
  "--mmproj", $Mmproj,
  "--ctx", "$Ctx",
  "--chunk", "$Chunk",
  "--queue", "$Queue",
  "--effort", "medium"
)

function Stop-PortListener([int]$p) {
  $conns = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique
  foreach ($pid0 in $conns) {
    $pr = Get-Process -Id $pid0 -ErrorAction SilentlyContinue
    if ($pr -and $pr.ProcessName -in @("ie-serve", "llama-server")) {
      Write-WatchLog "Stopping stale $($pr.ProcessName) (PID $pid0) on port $p"
      Stop-Process -Id $pid0 -Force -ErrorAction SilentlyContinue
      Start-Sleep -Seconds 2
    }
  }
}

Write-WatchLog "Watchdog started (port=$Port, ctx=$Ctx, chunk=$Chunk, GPU=0, Wave 83 Graduated Certified: W81C2-GlobalFP8Skip+W83B-Sigma0.85+FP8-13GlobKV+T64-32.7ms+W79-SiliconVC+T64R128=0+BF16Arena=0+HeadTopK=1+NVMe-DF-W71+L2RAM8GB+262K+Vision)"
$backoff = 3

try {
  while ($true) {
    Stop-PortListener -p $Port
    $OutLog = Join-Path $LogDir "ie-serve-$Port.out.log"
    $ErrLog = Join-Path $LogDir "ie-serve-$Port.err.log"
    if ((Test-Path $ErrLog) -and ((Get-Item $ErrLog).Length -gt 20MB)) {
      Move-Item -Path $ErrLog -Destination "$ErrLog.prev" -Force -ErrorAction SilentlyContinue
    }
    $startTime = Get-Date
    $proc = Start-Process -FilePath $Bin -ArgumentList $ArgList -WindowStyle Hidden `
      -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog -PassThru
    Write-WatchLog "Started ie-serve.exe (PID $($proc.Id)) on http://${BindHost}:${Port}/v1"

    $ready = $false
    $deadline = (Get-Date).AddSeconds(300)
    while (-not $proc.HasExited -and (Get-Date) -lt $deadline) {
      try {
        $r = Invoke-RestMethod -Uri "http://${BindHost}:${Port}/health" -TimeoutSec 3
        if ($r.status -eq "ok") {
          $ready = $true
          Write-WatchLog "HEALTHY: ie-serve.exe PID $($proc.Id) ready in $([math]::Round(((Get-Date)-$startTime).TotalSeconds,1))s"
          break
        }
      } catch {}
      Start-Sleep -Seconds 2
    }

    if (-not $ready) {
      Write-WatchLog "Startup failed or timed out for PID $($proc.Id) (exited=$($proc.HasExited)); restarting in ${backoff}s"
      if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
      Start-Sleep -Seconds $backoff
      $backoff = [Math]::Min(30, $backoff * 2)
      continue
    }

    $failCount = 0
    while (-not $proc.HasExited) {
      Start-Sleep -Seconds 15
      if ($proc.HasExited) { break }
      try {
        $r = Invoke-RestMethod -Uri "http://${BindHost}:${Port}/health" -TimeoutSec 5
        if ($r.status -eq "ok") {
          $failCount = 0
          if (((Get-Date) - $startTime).TotalSeconds -gt 120) { $backoff = 3 }
        } else {
          $failCount++
        }
      } catch {
        $failCount++
      }
      if ($failCount -ge 5) {
        Write-WatchLog "PID $($proc.Id) failed 5 consecutive /health checks; recycling..."
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        break
      }
    }

    $ec = if ($proc.HasExited) { $proc.ExitCode } else { -1 }
    Write-WatchLog "ie-serve.exe (PID $($proc.Id)) exited (code=$ec); restarting in ${backoff}s"
    Start-Sleep -Seconds $backoff
    $backoff = [Math]::Min(30, $backoff * 2)
  }
} finally {
  $mutex.ReleaseMutex() | Out-Null
  $mutex.Dispose()
}
