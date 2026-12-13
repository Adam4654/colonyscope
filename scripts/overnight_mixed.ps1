# Overnight run: train both models on mixed imaging conditions and compare them with the quick (lower-resolution) models.
#
# Start it from the project root, with the laptop plugged in:
#     powershell -ExecutionPolicy Bypass -File scripts\overnight_mixed.ps1
#
# What it does (expected time on an RTX 3060 Laptop 6GB, total ~6 h, budget 8-9 h):
#   1. prepare data/mixed: split, YOLO images, colony crops                      ~30 min
#   2. evaluate the OLD quick models on the mixed test set (baseline)           ~20 min
#   3. train the counter on mixed data (configs/counter_mixed.yaml)             ~4 h
#   4. train the classifier on mixed data (configs/classifier_mixed.yaml)       ~40 min
#   5. evaluate the NEW models on the same mixed test set                       ~20 min
# A failed step is logged and the script continues with every step that does not depend on it.
# Logs: runs/overnight/<date_time>/  (one .log per step + summary.txt). Watch live with:
#     Get-Content runs\overnight\<date_time>\03_train_counter.log -Tail 20 -Wait

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "python" }
$env:PYTHONUNBUFFERED = "1"

$Stamp = Get-Date -Format "yyyyMMdd_HHmm"
$LogDir = Join-Path $Root "runs\overnight\$Stamp"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Summary = Join-Path $LogDir "summary.txt"

# Keep Windows awake while this script runs (no permanent change to power settings).
# Closing the laptop lid can still put it to sleep: keep the lid open, or set "lid close = do nothing" for the night.
Add-Type -Namespace Win32 -Name Power -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

function Write-Summary($text) {
    $line = "$(Get-Date -Format 'HH:mm:ss')  $text"
    Write-Host $line
    Add-Content -Path $Summary -Value $line
}

function Run-Step($name, $arguments) {
    $log = Join-Path $LogDir "$name.log"
    Write-Summary "START $name"
    $t0 = Get-Date
    # cmd /c keeps stdout and stderr of python in one plain log file and gives us the exit code
    cmd /c "`"$Python`" $arguments > `"$log`" 2>&1"
    $code = $LASTEXITCODE
    $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    if ($code -eq 0) { Write-Summary "OK    $name ($min min)" } else { Write-Summary "FAIL  $name ($min min, exit code $code) -> see $log" }
    return ($code -eq 0)
}

function Latest-Run($folder, $pattern) {
    $d = Get-ChildItem -Path $folder -Directory -Filter $pattern -ErrorAction SilentlyContinue |
         Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($d) { return $d.FullName } else { return $null }
}

Write-Summary "Overnight mixed-condition run, logs in $LogDir"
$OldCounter = "runs\counter\yolo11n_quick\weights\best.pt"
$OldClassifier = "runs\classifier\resnet18_quick\best.pt"
$Data = "configs\data_mixed.yaml"

# 1. data
$ok = (Run-Step "01_split" "scripts\prepare_data.py --config $Data split")
if ($ok) { $ok = (Run-Step "01_yolo" "scripts\prepare_data.py --config $Data yolo") }
$okCrops = $false
if ($ok) { $okCrops = (Run-Step "01_crops" "scripts\prepare_data.py --config $Data crops") }
if (-not $ok) { Write-Summary "Data preparation failed, nothing else can run."; exit 1 }

# 2. baseline: old models on the mixed test set, fixed threshold 0.3 (the one picked on lower-resolution val)
Run-Step "02_eval_old_counter" "scripts\evaluate.py counter --weights $OldCounter --data-config $Data --conf 0.3 --tag mixed_old" | Out-Null
if ($okCrops) { Run-Step "02_eval_old_classifier" "scripts\evaluate.py classifier --weights $OldClassifier --data-config $Data --tag mixed_old" | Out-Null }

# 3. train the counter
$okCounter = (Run-Step "03_train_counter" "scripts\train.py counter --config configs\counter_mixed.yaml --data-config $Data")

# 4. train the classifier
$okClassifier = $false
if ($okCrops) { $okClassifier = (Run-Step "04_train_classifier" "scripts\train.py classifier --config configs\classifier_mixed.yaml --data-config $Data") }

# 5. new models on the same test set. The counter threshold is picked on the MIXED val set (not on test).
$NewCounterDir = Latest-Run "runs\counter" "yolo11n_mixed*"
if ($okCounter -and $NewCounterDir) {
    Run-Step "05_eval_new_counter" "scripts\evaluate.py counter --weights `"$NewCounterDir\weights\best.pt`" --data-config $Data --tag mixed_new" | Out-Null
} else { Write-Summary "SKIP  05_eval_new_counter (counter training failed)" }

$NewClassifierDir = Latest-Run "runs\classifier" "resnet18_mixed*"
if ($okClassifier -and $NewClassifierDir) {
    Run-Step "05_eval_new_classifier" "scripts\evaluate.py classifier --weights `"$NewClassifierDir\best.pt`" --data-config $Data --tag mixed_new" | Out-Null
} else { Write-Summary "SKIP  05_eval_new_classifier (classifier training failed)" }

Write-Summary "DONE. Compare runs\eval\counter_mixed_old with runs\eval\counter_mixed_new (by_background.csv), and the same for classifier_mixed_old / classifier_mixed_new."
Write-Summary "New counter: $NewCounterDir"
Write-Summary "New classifier: $NewClassifierDir"
[Win32.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null   # allow sleep again
