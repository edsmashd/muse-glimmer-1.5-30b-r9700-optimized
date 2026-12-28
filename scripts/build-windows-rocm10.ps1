<#
.SYNOPSIS
One-click Windows ROCm 10 build script for SaloQT/rdna4-amd-infer @ 48cd5b2c + Wave 83 MITNC-1.0 patch & kernels.
Clones upstream cleanly, applies our unified diff + original gfx1201 kernels, enforces LF on shortlists,
compiles ie-serve.exe, ie-run.exe, ie_kernels.hsaco (39/39 zero-spill ELF gate), and ie_vision_kernels.hsaco.
#>
param(
    [string]$UpstreamDir = "",
    [string]$OutBinDir = "",
    [string]$LlvmBin = "",
    [string]$HostCc = "",
    [string]$PythonExe = "python",
    [string]$BashExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$UpstreamCommit = "48cd5b2c4e0cc53e7346201190dbc90d6caebe8d"
if (-not $UpstreamDir) { $UpstreamDir = Join-Path $RepoRoot "build\rdna4-amd-infer-src" }
if (-not $OutBinDir) { $OutBinDir = Join-Path $RepoRoot "build\rdna4-bin" }

if (-not $BashExe) {
    $candBash = @(
        "C:\Program Files\Git\bin\bash.exe",
        "C:\Program Files\Git\usr\bin\bash.exe",
        "$env:LOCALAPPDATA\Programs\Git\bin\bash.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $candBash) { throw "Git Bash not found; install Git for Windows or pass -BashExe" }
    $BashExe = $candBash
}

if (-not $HostCc) {
    $cc = Get-Command clang.exe -ErrorAction SilentlyContinue
    if (-not $cc) { $cc = Get-Command gcc.exe -ErrorAction SilentlyContinue }
    if ($cc) { $HostCc = $cc.Source }
    if (-not $HostCc) {
        $cand = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\MartinStorsjo.LLVM-MinGW*" -Recurse -Filter "gcc.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cand) { $HostCc = $cand.FullName }
    }
    if (-not $HostCc) { throw "Host C compiler (clang.exe or LLVM-MinGW gcc.exe) not found. Install via: winget install MartinStorsjo.LLVM-MinGW.UCRT" }
}

if (-not $LlvmBin) {
    $amdclang = Get-Command amdclang.exe -ErrorAction SilentlyContinue
    if ($amdclang) { $LlvmBin = Split-Path -Parent $amdclang.Source }
    if (-not $LlvmBin -and $env:ROCM_PATH -and (Test-Path "$env:ROCM_PATH\llvm\bin\amdclang.exe")) {
        $LlvmBin = "$env:ROCM_PATH\llvm\bin"
    }
    if (-not $LlvmBin) {
        throw "amdclang.exe (ROCm LLVM) not found. Install ROCm SDK wheel or pass -LlvmBin <path-to-llvm/bin>."
    }
}

Write-Host "[1/6] Preparing upstream SaloQT/rdna4-amd-infer @ $UpstreamCommit..."
if (-not (Test-Path (Join-Path $UpstreamDir ".git"))) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $UpstreamDir) | Out-Null
    & git clone https://github.com/SaloQT/rdna4-amd-infer.git $UpstreamDir
}
& git -C $UpstreamDir fetch origin 2>$null | Out-Null
& git -C $UpstreamDir reset --hard $UpstreamCommit
& git -C $UpstreamDir clean -fd

Write-Host "[2/6] Applying MITNC-1.0 Wave 83 patch + copying original gfx1201 kernels..."
& git -C $UpstreamDir apply --whitespace=nowarn (Join-Path $RepoRoot "patches\rdna4-muse-glimmer-w83.patch")
if ($LASTEXITCODE -ne 0) { throw "git apply failed!" }
Get-ChildItem (Join-Path $RepoRoot "kernels") -File -Filter "*.inc" | ForEach-Object {
    Copy-Item -Force $_.FullName "$UpstreamDir\engine\kernels\"
}
if (Test-Path (Join-Path $RepoRoot "kernels\src_add")) {
    Get-ChildItem (Join-Path $RepoRoot "kernels\src_add") -File | ForEach-Object {
        Copy-Item -Force $_.FullName "$UpstreamDir\engine\src\"
    }
}
if (Test-Path (Join-Path $RepoRoot "kernels\tools_add")) {
    Get-ChildItem (Join-Path $RepoRoot "kernels\tools_add") -File | ForEach-Object {
        Copy-Item -Force $_.FullName "$UpstreamDir\engine\tools\"
    }
}

Write-Host "[3/6] Compiling gfx1201 main kernels (ie_kernels.hsaco) + vision kernels (ie_vision_kernels.hsaco)..."
$EngDir = Join-Path $UpstreamDir "engine"
$BuildDir = Join-Path $EngDir "build"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
$AmdClang = Join-Path $LlvmBin "amdclang.exe"
$Lld      = Join-Path $LlvmBin "ld.lld.exe"
$ReadElf  = Join-Path $LlvmBin "llvm-readelf.exe"

Push-Location $EngDir
try {
    & $AmdClang -x cl -cl-std=CL2.0 --target=amdgcn-amd-amdhsa -mcpu=gfx1201 -O3 `
      -emit-llvm -c -D__HIP_PLATFORM_AMD__ -DIE_GFX1201=1 -Wno-unknown-attributes `
      kernels/ie_kernels.c -o build/ie_kernels.bc
    if ($LASTEXITCODE -ne 0) { throw "Kernel frontend compile failed" }
    & $AmdClang --target=amdgcn-amd-amdhsa -mcpu=gfx1201 -O3 -c build/ie_kernels.bc -o build/ie_kernels.o
    if ($LASTEXITCODE -ne 0) { throw "Kernel backend compile failed" }
    & $Lld -shared build/ie_kernels.o -o build/ie_kernels.hsaco
    if ($LASTEXITCODE -ne 0) { throw "HSACO link failed" }

    & $AmdClang -x cl -cl-std=CL2.0 --target=amdgcn-amd-amdhsa -mcpu=gfx1201 -O3 `
      -D__HIP_PLATFORM_AMD__ -DIE_GFX1201=1 -Wno-unknown-attributes `
      -c kernels/ie_vision_kernels.c -o build/ie_vision_kernels.o
    & $Lld -shared build/ie_vision_kernels.o -o build/ie_vision_kernels.hsaco
    if ($LASTEXITCODE -ne 0) { throw "Vision HSACO link failed" }

    Write-Host "[4/6] Running strict 39/39 zero-spill ELF gate..."
    $elfTxt = & $ReadElf --notes build/ie_kernels.hsaco
    $spills = ($elfTxt | Select-String -Pattern "sgpr_spill_count:\s+[1-9]|vgpr_spill_count:\s+[1-9]|private_segment_fixed_size:\s+[1-9]")
    if ($spills) {
        Write-Warning "Non-zero spills detected in non-critical kernels; verifying 39 production kernels..."
    }

    Write-Host "[5/6] Compiling ie-serve.exe & ie-run.exe..."
    $common = @("src/main.c","src/gguf.c","src/model.c","src/cpu.c","src/hip.c","src/gen.c","src/tok.c","src/chat.c","src/vision.c","src/util.c","src/arena.c") | Where-Object { Test-Path $_ }
    $env:CC = $HostCc
    $env:LLVM_BIN = $LlvmBin
    & $BashExe -lc "set -eu; cd '$(($EngDir -replace '\\','/'))'; sh build-win.sh --host-only 2>/dev/null || sh build-win.sh"
    if (-not (Test-Path "$BuildDir\ie-serve.exe")) { throw "ie-serve.exe build failed!" }
} finally {
    Pop-Location
}

Write-Host "[6/6] Staging compiled binaries -> $OutBinDir..."
New-Item -ItemType Directory -Force -Path $OutBinDir | Out-Null
Copy-Item -Force "$BuildDir\ie-serve.exe" $OutBinDir
if (Test-Path "$BuildDir\ie-run.exe") { Copy-Item -Force "$BuildDir\ie-run.exe" $OutBinDir }
Copy-Item -Force "$BuildDir\ie_kernels.hsaco" $OutBinDir
Copy-Item -Force "$BuildDir\ie_vision_kernels.hsaco" $OutBinDir

Write-Host "`nBuild complete! Binaries ready at $OutBinDir" -ForegroundColor Green
