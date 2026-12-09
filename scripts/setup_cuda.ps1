# GPU-окружение .venv-cuda (NAUC-11).
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_cuda.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_cuda.ps1 -Cuda cu126     # выбрать сборку вручную
#
# Какую сборку PyTorch брать — решает драйвер (nvidia-smi, «CUDA Version» / «CUDA UMD Version»):
#   драйвер 551.x (CUDA 12.4), RTX 4060  -> cu126  (cu128 требует драйвер >= 570)
#   драйвер >= 570 (CUDA 12.8+), RTX 40xx -> cu128 или cu126
#   RTX 50xx (Blackwell, sm_120)          -> только cu128 и новее
param(
    [string]$Cuda = "auto",
    [string]$PyVersion = "3.13",
    [string]$Venv = ".venv-cuda"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if ($Cuda -eq "auto") {
    $smi = (& nvidia-smi 2>$null) -join "`n"
    if (-not $smi) { throw "nvidia-smi не найден: нет драйвера NVIDIA. Для CPU: -Cuda cpu" }
    $gpu = (& nvidia-smi --query-gpu=name --format=csv,noheader) | Select-Object -First 1
    $m = [regex]::Match($smi, "CUDA (UMD )?Version:\s*([0-9]+)\.([0-9]+)")
    $drvCuda = [double]("$($m.Groups[2].Value).$($m.Groups[3].Value)")
    if ($gpu -match "RTX 50") { $Cuda = "cu128" }
    elseif ($drvCuda -ge 12.8) { $Cuda = "cu128" }
    elseif ($drvCuda -ge 12.4) { $Cuda = "cu126" }
    else { throw "Драйвер поддерживает только CUDA $drvCuda — обновите драйвер NVIDIA" }
    Write-Host "GPU: $gpu, драйвер до CUDA $drvCuda -> сборка $Cuda"
}
$index = if ($Cuda -eq "cpu") { "https://download.pytorch.org/whl/cpu" } else { "https://download.pytorch.org/whl/$Cuda" }

if (-not (Test-Path "$Venv\Scripts\python.exe")) { & py "-$PyVersion" -m venv $Venv }
$py = "$Venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch --index-url $index
& $py -m pip install -r requirements.txt
& $py -m pip install -r requirements-service.txt
& $py -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU', torch.cuda.get_device_name(0) if ok else 'нет'); x=torch.randn(512,512,device='cuda' if ok else 'cpu'); print('matmul ok', float((x@x).sum())==float((x@x).sum()))"
