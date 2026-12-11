<#
.SYNOPSIS
  FraudShield v2: install everything, get the data, run every red-team and training stage,
  and build the Windows desktop app. One script, safe to re-run.

.DESCRIPTION
  Steps (each one writes a marker in data\generated\setup_markers, so a re-run skips
  what already finished; -Force runs everything again):

    1  prerequisites   Python 3.11, Node LTS, Rust, VS 2022 C++ Build Tools, Git, WebView2 (winget)
    2  python env      reuses backend\red if it exists (your venv with CUDA torch), else creates .venv
    3  packages        backend\requirements.txt, CUDA torch only if torch is missing
    4  checks          backend\.env has Supabase / Kaggle / Hugging Face keys (values never printed)
    5  ollama          optional (-WithOllama): Ollama models in D:\Ollama\models, qwen2.5:1.5b
    6  data            Kaggle + Hugging Face public datasets into data\raw (never uploaded)
    7  red team        text red-team cells + hard negatives
    8  training        tabular (all model families), adaptive red-team loops, voice, face, text, document
    9  app             npm ci + tauri build; the installer is copied to dist_app\

  Every training step is a logged run: open the app's Runs, Pipeline, Improvement and
  Audit trail pages to see data, hyperparameters, curves, what changed and the verdict.
  A failed step is reported at the end and does not stop the others.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\setup_and_run.ps1
.EXAMPLE
  .\setup_and_run.ps1 -Quick              # small samples, about 1-2 hours, to check everything works
.EXAMPLE
  .\setup_and_run.ps1 -SkipTraining       # install + build the app only
.EXAMPLE
  .\setup_and_run.ps1 -Only voice,text -Force
#>
[CmdletBinding()]
param(
  [switch]$Quick,            # smoke-sized runs (registered under <domain>__smoke, never mixed with full runs)
  [switch]$SkipInstall,
  [switch]$SkipData,
  [switch]$SkipTraining,
  [switch]$SkipBuild,
  [switch]$WithOllama,
  [switch]$WithInTheWild,    # +8.2 GB In-the-Wild voice deepfakes (cross-domain test)
  [switch]$InstallApp,       # run the built installer at the end
  [switch]$Force,            # ignore the "already done" markers
  [string[]]$Only = @(),     # run only these training stages: behaviour, tabular, adaptive, voice, face, text, kyc, gnn, document
  [string]$OllamaDir = "D:\Ollama"
)

$ErrorActionPreference = "Continue"   # native tools write warnings to stderr; failures are caught per step
$ProgressPreference = "SilentlyContinue"
$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Repo
$Gen = Join-Path $Repo "data\generated"
$Markers = Join-Path $Gen "setup_markers"
$Logs = Join-Path $Gen "setup_logs"
New-Item -ItemType Directory -Force -Path $Markers, $Logs | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
Start-Transcript -Path (Join-Path $Logs "setup_$Stamp.log") | Out-Null
$Results = New-Object System.Collections.Generic.List[object]
$V2 = Join-Path $Repo "backend\defend\v2"

function Say($msg, $color = "Cyan") { Write-Host ""; Write-Host "==> $msg" -ForegroundColor $color }
function Info($msg) { Write-Host "    $msg" -ForegroundColor Gray }
function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
function Refresh-Path {
  $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User") + ";" + "$env:USERPROFILE\.cargo\bin"
}
function Done($name) { return (-not $Force) -and (Test-Path (Join-Path $Markers "$name.done")) }
function Mark($name) { Set-Content -Path (Join-Path $Markers "$name.done") -Value (Get-Date -Format s) }

# Runs one step, records ok/failed/skipped, never throws.
# Explicit param block: in v1 of this script the "-NoMarker {...}" call form left $Body empty
# on Windows PowerShell 5.1 ("The expression after '&' ... was not valid").
function Step {
  param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Name,
    [Parameter(Mandatory = $true, Position = 1)][scriptblock]$Body,
    [switch]$NoMarker
  )
  if (-not $NoMarker -and (Done $Name)) { Info "[$Name] already done (use -Force to redo)"; $Results.Add([pscustomobject]@{Step=$Name; Result="skipped (done before)"; Minutes=0}); return }
  Say $Name
  $t0 = Get-Date
  try {
    $global:LASTEXITCODE = 0
    & $Body
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "exit code $LASTEXITCODE" }
    if (-not $NoMarker) { Mark $Name }
    $Results.Add([pscustomobject]@{Step=$Name; Result="ok"; Minutes=[math]::Round(((Get-Date)-$t0).TotalMinutes,1)})
  } catch {
    Write-Host "    [$Name] FAILED: $($_.Exception.Message)" -ForegroundColor Red
    if ($_.InvocationInfo) { Write-Host "    at: $($_.InvocationInfo.PositionMessage)" -ForegroundColor DarkRed }
    $Results.Add([pscustomobject]@{Step=$Name; Result="FAILED: $($_.Exception.Message)"; Minutes=[math]::Round(((Get-Date)-$t0).TotalMinutes,1)})
  }
  $global:LASTEXITCODE = 0
}
# Named PyRun, not Py: PowerShell resolves "py" (the Windows launcher) to a function called Py first.
function PyRun { & $script:Python @args; if ($LASTEXITCODE -ne 0) { throw "python $($args[0]) exited with $LASTEXITCODE" } }
function Want($stage) { return ($Only.Count -eq 0) -or ($Only -contains $stage) }

function Winget-Install($id, $label) {
  if (-not (Have "winget")) { throw "winget is missing. Install 'App Installer' from the Microsoft Store, then re-run." }
  Info "installing $label ($id) with winget ..."
  winget install --id $id -e --silent --accept-package-agreements --accept-source-agreements | Out-Host
  Refresh-Path
}

# Loads backend\.env into this process only (KEY=VALUE lines). Values are never printed.
function Load-DotEnv($path) {
  if (-not (Test-Path $path)) { return @() }
  $keys = @()
  foreach ($line in Get-Content $path) {
    if ($line -match '^\s*#' -or $line -notmatch '=') { continue }
    $k, $v = $line -split '=', 2
    $k = $k.Trim(); $v = $v.Trim().Trim('"').Trim("'")
    if ($k -and $v) { [Environment]::SetEnvironmentVariable($k, $v, "Process"); $keys += $k }
  }
  return $keys
}

Write-Host "FraudShield v2 setup  |  repo: $Repo  |  quick: $Quick" -ForegroundColor White

# ---------------------------------------------------------------- 1 prerequisites
if (-not $SkipInstall) {
  Step "prerequisites" -NoMarker:$true -Body {
    Refresh-Path
    $py311 = $false
    if (Have "py.exe") { & py.exe -3.11 -c "import sys" 2>$null; $py311 = ($LASTEXITCODE -eq 0) }
    if (-not $py311 -and -not (Test-Path "$Repo\backend\red\Scripts\python.exe")) { Winget-Install "Python.Python.3.11" "Python 3.11" } else { Info "Python 3.11 ok" }
    if (-not (Have "node")) { Winget-Install "OpenJS.NodeJS.LTS" "Node.js LTS" } else { Info "Node $(node --version) ok" }
    if (-not (Have "git")) { Winget-Install "Git.Git" "Git" } else { Info "Git ok" }
    if (-not (Have "cargo")) {
      Winget-Install "Rustlang.Rustup" "Rust (rustup)"
      if (Have "rustup") { rustup default stable-msvc | Out-Host }
    } else { Info "Rust $(cargo --version) ok" }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vc = $null
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) { $vc = & "$vswhere" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath }
    if (-not $vc) {
      Info "installing Visual Studio 2022 Build Tools (C++), needed by Rust/Tauri; this takes a while ..."
      winget install --id Microsoft.VisualStudio.2022.BuildTools -e --silent --accept-package-agreements --accept-source-agreements `
        --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended" | Out-Host
    } else { Info "VS C++ build tools ok" }
    $wv = Get-ItemProperty "HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" -ErrorAction SilentlyContinue
    if (-not $wv) { Winget-Install "Microsoft.EdgeWebView2Runtime" "WebView2 runtime" } else { Info "WebView2 $($wv.pv) ok" }
    $global:LASTEXITCODE = 0
  }
}

# ---------------------------------------------------------------- 2 python env
$Red = Join-Path $Repo "backend\red\Scripts\python.exe"
$Venv = Join-Path $Repo ".venv\Scripts\python.exe"
if (Test-Path $Red) { $script:Python = $Red; Info "using the existing venv backend\red" }
else {
  if (-not (Test-Path $Venv)) {
    Say "creating .venv (Python 3.11)"
    if (Have "py.exe") { py.exe -3.11 -m venv (Join-Path $Repo ".venv") } else { python -m venv (Join-Path $Repo ".venv") }
  }
  $script:Python = $Venv
}
# Put the venv's Scripts folder first on PATH, as activate.ps1 would: tools such as the
# kaggle CLI live there and are called by the Python scripts.
$env:Path = (Split-Path -Parent $script:Python) + ";" + $env:Path
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# ---------------------------------------------------------------- 3 packages
if (-not $SkipInstall) {
  Step "python-packages-v2" {   # renamed: the v1 step could leave a non-2.2 torch that breaks facenet
    PyRun -m pip install --upgrade pip wheel | Out-Host
    # If cv2 already imports (backend\red ships opencv-contrib-python), drop the opencv-python
    # line: installing it next to opencv-contrib-python overwrites the same cv2 package.
    $req = Join-Path $Repo "backend\requirements.txt"
    & $script:Python -c "import cv2" 2>$null
    if ($LASTEXITCODE -eq 0) {
      $tmp = Join-Path $env:TEMP "fs_requirements.txt"
      Get-Content $req | Where-Object { $_ -notmatch '^\s*opencv-python' } | Set-Content $tmp
      $req = $tmp
      Info "cv2 already installed; not touching opencv"
    }
    $global:LASTEXITCODE = 0
    PyRun -m pip install -r $req | Out-Host
    # Need a CUDA torch, and it must stay 2.2.x while facenet-pytorch 2.6.0 (video-KYC) is
    # installed: facenet pins torch <2.3 and torchvision <0.18. cu121 runs on the RTX 3050.
    $torchcheck = @'
import sys, importlib.util
try:
    import torch
    ok = torch.cuda.is_available()
    v = torch.__version__
except Exception:
    ok, v = False, 'none'
facenet = importlib.util.find_spec('facenet_pytorch') is not None
sys.exit(0 if ok and (not facenet or v.startswith('2.2.')) else 3)
'@
    & $script:Python -c $torchcheck 2>$null
    $rc = $LASTEXITCODE; $global:LASTEXITCODE = 0
    if ($rc -ne 0) {
      Info "installing torch 2.2.2 + torchvision 0.17.2 + torchaudio 2.2.2 (CUDA 12.1) ..."
      PyRun -m pip install "torch==2.2.2" "torchvision==0.17.2" "torchaudio==2.2.2" --index-url https://download.pytorch.org/whl/cu121 --force-reinstall --no-deps | Out-Host
      PyRun -c "import torch; assert torch.cuda.is_available(), 'CUDA still not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
    } else { Info "torch with CUDA already installed; leaving it alone" }
    PyRun -c "import torch, lightgbm, xgboost, catboost, sklearn, transformers, rapidocr_onnxruntime, fastapi; print('python packages ok, cuda:', torch.cuda.is_available())"
  }
}

# Repair (runs every time, cheap): opencv-python installed next to opencv-contrib-python
# overwrites the shared cv2 package. Keep contrib, the one backend\red was built with.
if (-not $SkipInstall) {
  $cvfix = @'
import importlib.metadata as m
names = {(d.metadata['Name'] or '').lower(): d.version for d in m.distributions()}
if 'opencv-python' in names and 'opencv-contrib-python' in names:
    print(names['opencv-contrib-python'])
'@
  $contrib = (& $script:Python -c $cvfix 2>$null)
  $global:LASTEXITCODE = 0
  if ($contrib) {
    Say "repairing OpenCV (opencv-python was installed over opencv-contrib-python $contrib)"
    & $script:Python -m pip uninstall -y opencv-python | Out-Host
    & $script:Python -m pip install --force-reinstall --no-deps "opencv-contrib-python==$contrib" | Out-Host
    $global:LASTEXITCODE = 0
  }
}

# ---------------------------------------------------------------- 4 checks
Say "checking backend\.env"
$keys = Load-DotEnv (Join-Path $Repo "backend\.env")
$keys += Load-DotEnv (Join-Path $Repo ".env")
foreach ($need in @("SUPABASE_URL", "SUPABASE_ANON_KEY", "KAGGLE_API_TOKEN", "HF_TOKEN")) {
  if ($keys -contains $need) { Info "$need set" } else { Write-Host "    $need is missing in backend\.env" -ForegroundColor Yellow }
}
if (-not ($keys -contains "KAGGLE_API_TOKEN") -and -not (Test-Path "$env:USERPROFILE\.kaggle\kaggle.json")) {
  Write-Host "    Kaggle downloads need KAGGLE_API_TOKEN in backend\.env or %USERPROFILE%\.kaggle\kaggle.json" -ForegroundColor Yellow
}
Write-Host "    Reminder: the Supabase and Hugging Face keys were visible in a screenshot on 2026-09-01. Rotate them if you have not." -ForegroundColor Yellow
[Environment]::SetEnvironmentVariable("FRAUDSHIELD_REPO", $Repo, "User")   # the desktop app finds the engine with this
$env:FRAUDSHIELD_REPO = $Repo
$env:FRAUDSHIELD_WHERE = "laptop ($env:COMPUTERNAME)"

# ---------------------------------------------------------------- 5 ollama (optional)
if ($WithOllama) {
  Step "ollama" {
    New-Item -ItemType Directory -Force -Path (Join-Path $OllamaDir "models") | Out-Null
    [Environment]::SetEnvironmentVariable("OLLAMA_MODELS", (Join-Path $OllamaDir "models"), "User")
    $env:OLLAMA_MODELS = Join-Path $OllamaDir "models"
    if (-not (Have "ollama")) {
      winget install --id Ollama.Ollama -e --silent --accept-package-agreements --accept-source-agreements --location $OllamaDir | Out-Host
      Refresh-Path
      if (Test-Path "$OllamaDir\ollama.exe") { $env:Path += ";$OllamaDir" }
    }
    ollama pull qwen2.5:1.5b | Out-Host
  }
}

# ---------------------------------------------------------------- 6 data
if (-not $SkipData) {
  Step "data-tabular" { PyRun (Join-Path $V2 "acquire_v2.py") }
  $media = @("asvspoof", "faces140k", "sms_spam")
  if ($WithInTheWild) { $media += "itw" }
  Step "data-media" { PyRun (Join-Path $V2 "acquire_media.py") --only @media }
}

# ---------------------------------------------------------------- 7 + 8 red team and training
if (-not $SkipTraining) {
  $q = $Quick.IsPresent
  $sfx = ""; if ($q) { $sfx = "-quick" }

  if (Want "text") { Step "redteam-text" { PyRun (Join-Path $V2 "redteam_text.py") } }
  if (Want "behaviour") {
    # customer histories with the 4 transaction attack families inside them, then the behaviour model
    $a = @((Join-Path $V2 "redteam_behaviour.py"))
    if ($q) { $a += @("--customers", "1500", "--attacks-per-cell", "10") }
    Step "redteam-behaviour$sfx" { PyRun @a }
    $a = @((Join-Path $V2 "train_v2.py"), "--domain", "behaviour")
    if ($q) { $a += @("--model", "lightgbm") } else { $a += "--all-models" }
    Step "train-behaviour$sfx" { PyRun @a }
    # adaptive red team: targets the weakest validation cells, frozen test set, held-out cells never trained on
    $a = @((Join-Path $V2 "adaptive_behaviour.py"), "--rounds", "3", "--fresh")
    Step "adaptive-behaviour$sfx" { PyRun @a }
  }

  if (Want "tabular") {
    foreach ($dom in @("paysim", "ieee_cis", "ulb_card", "baf", "elliptic", "ibm_aml")) {
      $a = @((Join-Path $V2 "train_v2.py"), "--domain", $dom)
      if ($q) { $a += @("--nrows", "300000", "--model", "lightgbm") } else { $a += "--all-models" }
      Step "train-$dom$sfx" { PyRun @a }
    }
  }
  if (Want "adaptive") {
    foreach ($dom in @("paysim", "ibm_aml", "ieee_cis")) {
      $a = @((Join-Path $V2 "adaptive_loop.py"), "--domain", $dom, "--rounds", "3")
      if ($q) { $a += @("--nrows", "300000", "--budget", "300") }
      Step "adaptive-$dom$sfx" { PyRun @a }
    }
  }
  if (Want "voice") {
    $a = @((Join-Path $V2 "train_voice_v2.py"), "--asvspoof-hf", "--compare-v1")
    if ($q) { $a += @("--smoke", "--max-train", "600", "--max-val", "300", "--max-test", "600", "--max-itw", "300") }
    Step "train-voice$sfx" { PyRun @a }
  }
  if (Want "face") {
    $a = @((Join-Path $V2 "train_face_v2.py"), "--hf")
    if ($q) { $a += @("--smoke", "--max-train", "2000", "--max-val", "500", "--max-test", "1000") }
    Step "train-face$sfx" { PyRun @a }
  }
  if (Want "text") {
    $a = @((Join-Path $V2 "train_text_v2.py"), "--all-models")
    if ($q) { $a += @("--smoke", "--max-difraud", "4000") }
    Step "train-text$sfx" { PyRun @a }
  }
  if (Want "kyc") {
    $a = @((Join-Path $V2 "train_kyc_v2.py"))
    if ($q) { $a += @("--smoke", "--max-lfw", "400") }
    Step "train-kyc$sfx" { PyRun @a }
  }
  if (Want "gnn") {
    # hybrid graph transformer (FraudGT-style + ST-CGNN parts) and its LightGBM baseline + late fusion
    $a = @((Join-Path $V2 "train_gnn_v2.py"), "--dataset", "ibm_aml")
    if ($q) { $a += @("--smoke", "--max-edges", "1500000", "--epochs", "5") }
    Step "train-gnn-ibm$sfx" { PyRun @a }
    $a = @((Join-Path $V2 "train_gnn_v2.py"), "--dataset", "elliptic")
    if ($q) { $a += @("--smoke", "--epochs", "60") }
    Step "train-gnn-elliptic$sfx" { PyRun @a }
  }
  if (Want "document") {
    $a = @((Join-Path $V2 "train_document_v2.py"))
    if ($q) { $a += @("--smoke", "--max-per-split", "150") }
    Step "train-document$sfx" { PyRun @a }
  }
}

# ---------------------------------------------------------------- 9 app
$Installer = $null
if (-not $SkipBuild) {
  Step "desktop-app" -NoMarker:$true -Body {
    Refresh-Path
    Push-Location (Join-Path $Repo "desktop")
    try {
      npm ci | Out-Host
      if ($LASTEXITCODE -ne 0) { throw "npm ci failed" }
      npm run tauri build | Out-Host
      if ($LASTEXITCODE -ne 0) { throw "tauri build failed (see the log above)" }
    } finally { Pop-Location }
    $nsis = Get-ChildItem (Join-Path $Repo "desktop\src-tauri\target\release\bundle\nsis") -Filter *.exe -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $nsis) { throw "no installer found under desktop\src-tauri\target\release\bundle\nsis" }
    $out = Join-Path $Repo "dist_app"
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    Get-ChildItem $out -File -ErrorAction SilentlyContinue | Remove-Item -Force      # only the newest build stays
    Copy-Item $nsis.FullName $out -Force
    $script:Installer = Join-Path $out $nsis.Name
    $exe = Join-Path $Repo "desktop\src-tauri\target\release\fraudshield-desktop.exe"   # cargo names it after the crate
    if (Test-Path $exe) { Copy-Item $exe (Join-Path $out "FraudShield.exe") -Force }
  }
  if ($InstallApp -and $script:Installer) { Say "installing the app"; Start-Process $script:Installer -Wait }
}

# ---------------------------------------------------------------- summary
Say "summary" "White"
$Results | Format-Table -AutoSize | Out-Host
if ($script:Installer) {
  Write-Host "Installer: $($script:Installer)" -ForegroundColor Green
  Write-Host "Portable exe: $(Join-Path $Repo 'dist_app\FraudShield.exe')" -ForegroundColor Green
}
Write-Host "Open the app, press 'Start engine' (System page) and look at Pipeline, Runs, Improvement and Audit trail." -ForegroundColor White
Write-Host "Full log: $(Join-Path $Logs "setup_$Stamp.log")" -ForegroundColor Gray
Stop-Transcript | Out-Null
