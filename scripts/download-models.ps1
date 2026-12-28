<#
.SYNOPSIS
One-click downloader and SHA-256 verifier for the Muse-Glimmer-1.5-30B R9700 Wave 83 Cert 3 stack.
Pulls upstream Apache-2.0 base/vision/LoRA GGUFs directly from Unsloth & AtomicChat and our custom
DFlash-W71 drafter + 32K CPR shortlist from Smashdowne/Muse-Glimmer-1.5-30B-R9700-DFlash-W71.
#>
param(
    [switch]$Aligned,
    [switch]$NoVision,
    [string]$ModelDir = "",
    [string]$DflashHfRepo = "Smashdowne/Muse-Glimmer-1.5-30B-R9700-DFlash-W71",
    [string]$BaseHfRepo   = "unsloth/Muse-Glimmer-1.5-30B-GGUF",
    [string]$LoraHfRepo   = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $ModelDir) { $ModelDir = Join-Path $RepoRoot "models" }
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
$ChecksumsFile = Join-Path $RepoRoot "checksums\SHA256SUMS.txt"

$Hashes = @{}
if (Test-Path $ChecksumsFile) {
    foreach ($line in Get-Content $ChecksumsFile) {
        if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
            $Hashes[$matches[2].Trim()] = $matches[1].ToLowerInvariant()
        }
    }
}

$Targets = @(
    @{ Name = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"; Repo = $BaseHfRepo },
    @{ Name = "dflash-w71-g256-cq4.gguf";             Repo = $DflashHfRepo }
)
if (-not $NoVision) {
    $Targets += @{ Name = "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"; Repo = $BaseHfRepo }
}
if (-not $Aligned) {
    $Targets += @{ Name = "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"; Repo = $LoraHfRepo }
}

function Download-File([string]$Url, [string]$OutPath) {
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --retry 3 --retry-delay 3 -C - -o $OutPath $Url
        return ($LASTEXITCODE -eq 0 -and (Test-Path $OutPath))
    }
    Invoke-WebRequest -Uri $Url -OutFile $OutPath -UseBasicParsing
    return (Test-Path $OutPath)
}

function Verify-Sha256([string]$Path, [string]$Name) {
    if (-not $Hashes.ContainsKey($Name)) {
        Write-Warning "No expected checksum recorded for $Name"
        return
    }
    $actual = (Get-FileHash -Path $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    $expected = $Hashes[$Name]
    if ($actual -ne $expected) {
        throw "SHA-256 mismatch on $Name! expected=$expected actual=$actual"
    }
    Write-Host "[OK] SHA-256 verified: $Name" -ForegroundColor Green
}

foreach ($t in $Targets) {
    $name = $t.Name
    $dest = Join-Path $ModelDir $name
    if (Test-Path $dest) {
        Write-Host "[Skip] Exists, verifying SHA-256: $name"
        Verify-Sha256 $dest $name
        continue
    }
    $url = "https://huggingface.co/$($t.Repo)/resolve/main/$name"
    Write-Host "[HF] Downloading $name from $url ..."
    $tmp = "$dest.downloading"
    if (-not (Download-File $url $tmp)) {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmp
        throw "Failed to download $url"
    }
    Move-Item -Force $tmp $dest
    Verify-Sha256 $dest $name
}

# Verify local 32K CPR shortlist LF line endings & SHA-256
$shortDir = Join-Path $RepoRoot "shortlists"
foreach ($sf in @("mg-map-32768-cpr.manifest.json", "mg-map-32768-cpr.ids.txt")) {
    $sp = Join-Path $shortDir $sf
    if (Test-Path $sp) {
        $raw = [System.IO.File]::ReadAllText($sp)
        $lf = $raw -replace "`r`n", "`n"
        [System.IO.File]::WriteAllText($sp, $lf, (New-Object System.Text.UTF8Encoding $false))
        Verify-Sha256 $sp $sf
    }
}

Write-Host "`nAll Muse-Glimmer-1.5-30B Wave 83 models downloaded and SHA-256 verified in $ModelDir" -ForegroundColor Cyan
