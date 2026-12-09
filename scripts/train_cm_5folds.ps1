# Все 5 фолдов модели на матрице связей на GPU одной командой + оценка, ансамбль фолдов, замер времени (NAUC-11).
#
#   powershell -ExecutionPolicy Bypass -File scripts\train_cm_5folds.ps1                       # реальные данные, 150 эпох
#   powershell -ExecutionPolicy Bypass -File scripts\train_cm_5folds.ps1 -Name cm60 -Epochs 60
#   powershell -ExecutionPolicy Bypass -File scripts\train_cm_5folds.ps1 -Synthetic 6000 -Epochs 60   # без реальных данных
#
# Все фолды идут в ОДНОМ процессе: train.py пишет oof_preds.npy / test_preds.npy / summary.json по всем фолдам
# прогона. Если запускать фолды отдельными процессами с одним --name, эти файлы перезапишутся последним фолдом
# и ансамбль в evaluate.py будет посчитан неверно.
# Лог: logs\<Name>.log (UTF-8). Итог: runs\<Name>\summary.json, reports\<Name>\, logs\<Name>_bench.log.
param(
    [string]$Name = "cm",
    [int]$Epochs = 150,
    [string]$Folds = "all",
    [string]$Cache = "data\cache",
    [int]$Synthetic = 0,
    [string]$Device = "cuda",
    [string]$Python = ".venv-cuda\Scripts\python.exe",
    [string]$Extra = ""
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"   # иначе вывод в лог приходит только в конце

# Вывод python -> консоль + лог в UTF-8 (Tee-Object в PowerShell 5.1 пишет UTF-16).
function Invoke-Logged([string]$Log, [string[]]$PyArgs) {
    $path = Join-Path (Get-Location) $Log
    [IO.File]::WriteAllText($path, "")
    $enc = New-Object System.Text.UTF8Encoding($false)
    $ErrorActionPreference = "Continue"     # stderr python (warnings) не должен останавливать скрипт
    & $Python @PyArgs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [IO.File]::AppendAllText($path, $l + "`n", $enc) }
    return $LASTEXITCODE
}
if (-not (Test-Path $Python)) { throw "Нет $Python. Сначала: powershell -ExecutionPolicy Bypass -File scripts\setup_cuda.ps1" }

& $Python -c "import torch,sys; ok=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0) if ok else 'GPU НЕДОСТУПЕН'); sys.exit(0 if ok or '$Device'=='cpu' else 1)"
if ($LASTEXITCODE -ne 0) { throw "CUDA недоступна в $Python" }

$data = if ($Synthetic -gt 0) { @("--synthetic", "$Synthetic") } else { @("--cache", $Cache) }
if ($Synthetic -eq 0 -and -not (Test-Path "$Cache\Y.npy")) {
    throw "Нет кэша $Cache. Сначала: $Python -m src.checkdata --raw путь\к\s2p --cache $Cache"
}
New-Item -ItemType Directory -Force logs | Out-Null
$t0 = Get-Date
$cmd = @("-m", "src.train", "--model", "cm_residual", "--features", "raw", "--folds", $Folds,
         "--epochs", "$Epochs", "--name", $Name, "--device", $Device) + $data
if ($Extra) { $cmd += $Extra.Split(" ") }
Write-Host "=== обучение -> logs\$Name.log"
$rc = Invoke-Logged "logs\$Name.log" $cmd
if ($rc -ne 0) { throw "Обучение упало, см. logs\$Name.log" }
Write-Host "=== обучение: $([math]::Round(((Get-Date) - $t0).TotalMinutes, 1)) мин"

$rc = Invoke-Logged "logs\${Name}_eval.log" @("-m", "src.evaluate", "--runs", "runs\$Name", "--ensemble", "--out", "reports\$Name")
if ($rc -ne 0) { throw "evaluate упал, см. logs\${Name}_eval.log" }
$rc = Invoke-Logged "logs\${Name}_bench.log" @("-m", "src.bench", "--run", "runs\$Name", "--out", "reports\$Name\speed.json")
if ($rc -ne 0) { throw "bench упал, см. logs\${Name}_bench.log" }
Write-Host "=== готово: runs\$Name, reports\$Name, logs\$Name*.log"
