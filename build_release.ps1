param(
    [string]$PythonExe = "",
    [switch]$AllowCpuOnly,
    [string]$OutZip = "AlphaLanguage-win64.zip"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-PythonCode {
    param(
        [string]$Exe,
        [string]$Code
    )
    $TmpPy = Join-Path ([System.IO.Path]::GetTempPath()) ("alphalang_" + [System.Guid]::NewGuid().ToString("N") + ".py")
    try {
        # Write UTF-8 without BOM so Python never receives U+FEFF regardless of PowerShell $OutputEncoding
        $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($TmpPy, $Code, $Utf8NoBom)
        & $Exe $TmpPy
    } finally {
        if (Test-Path $TmpPy) {
            Remove-Item -Force $TmpPy
        }
    }
}

if (-not $PythonExe) {
    if (Test-Path "venv_release\Scripts\python.exe") {
        $PythonExe = (Resolve-Path "venv_release\Scripts\python.exe").Path
    } elseif (Test-Path "venv\Scripts\python.exe") {
        $PythonExe = (Resolve-Path "venv\Scripts\python.exe").Path
    } else {
        throw "No venv_release or venv Python found. Pass -PythonExe explicitly."
    }
}
if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

Write-Host "[1/6] Checking PyTorch & PyInstaller in '$PythonExe'..."
$ProbeCode = @'
import sys
import os
try:
    import torch
except Exception as exc:
    sys.exit(f"ERROR: Failed to import torch: {exc}")
try:
    import PyInstaller
except Exception as exc:
    sys.exit(f"ERROR: Failed to import PyInstaller: {exc}")

torch_dir = os.path.dirname(torch.__file__)
total_bytes = 0
for dp, _, fns in os.walk(torch_dir):
    for fn in fns:
        total_bytes += os.path.getsize(os.path.join(dp, fn))
size_mb = total_bytes / (1024 * 1024)

print(f"Python:      {sys.executable}")
print(f"PyInstaller: {PyInstaller.__version__}")
print(f"PyTorch:     {torch.__version__} (CUDA={torch.version.cuda}, size={size_mb:.1f} MB)")
print(f"torch dir:   {torch_dir}")
if size_mb < 200.0:
    sys.exit(f"ERROR: PyTorch package is suspiciously small ({size_mb:.1f} MB < 200 MB).")
print("EXPECT_CUDA=" + ("1" if torch.version.cuda else "0"))
'@
$CudaProbe = Invoke-PythonCode -Exe $PythonExe -Code $ProbeCode

if ($LASTEXITCODE -ne 0) {
    throw "Pre-flight check failed."
}
$CudaProbe | ForEach-Object { if ($_ -notlike "EXPECT_CUDA=*") { Write-Host "  $_" } }
$ExpectCuda = ($CudaProbe -contains "EXPECT_CUDA=1") -and (-not $AllowCpuOnly)
if (-not ($CudaProbe -contains "EXPECT_CUDA=1")) {
    Write-Host "  [WARN] CPU-only PyTorch detected (smaller zip, no CUDA acceleration)."
}

Write-Host "[2/6] Running PyInstaller (--onedir)..."
$PyArgs = @("-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--console", "--name", "AlphaLanguage")
if (Test-Path "LOGO.ico") {
    $PyArgs += @("--icon", "LOGO.ico")
} else {
    Write-Host "  [WARN] LOGO.ico not found; building without custom icon."
}
$PyArgs += "main.py"

& $PythonExe @PyArgs
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE."
}

$DistDir = Join-Path (Get-Location).Path "dist\AlphaLanguage"
$ExePath = Join-Path $DistDir "AlphaLanguage.exe"
if (-not (Test-Path $ExePath)) {
    throw "Expected executable not found: $ExePath"
}

Write-Host "[3/6] Verifying bundled PyTorch inside '$DistDir'..."
$TorchDir = @((Join-Path $DistDir "_internal\torch"), (Join-Path $DistDir "torch")) |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $TorchDir) {
    throw "Bundled 'torch' directory is missing inside '$DistDir'. Aborting before packaging."
}
$TorchBytes = (Get-ChildItem -Path $TorchDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$TorchMB = [math]::Round($TorchBytes / 1MB, 1)
$HasCpuDll = Test-Path (Join-Path $TorchDir "lib\torch_cpu.dll")
$HasCudaDll = Test-Path (Join-Path $TorchDir "lib\torch_cuda.dll")
Write-Host "  Bundled torch: $TorchMB MB | torch_cpu.dll=$HasCpuDll | torch_cuda.dll=$HasCudaDll"
if ($TorchMB -lt 200.0) {
    throw "Bundled torch is too small ($TorchMB MB < 200 MB). Aborting."
}
if (-not $HasCpuDll) {
    throw "Missing torch\lib\torch_cpu.dll in bundle. Aborting."
}
if ($ExpectCuda -and (-not $HasCudaDll)) {
    throw "Expected CUDA bundle, but torch\lib\torch_cuda.dll is missing. Aborting."
}

Write-Host "[4/6] Copying agent_wiki, bin/*.bin, launch.bat, README.md..."
$DestWiki = Join-Path $DistDir "agent_wiki"
if (Test-Path $DestWiki) { Remove-Item -Recurse -Force $DestWiki }
Copy-Item -Recurse -Force "agent_wiki" $DestWiki

$DestBin = Join-Path $DistDir "bin"
if (Test-Path $DestBin) { Remove-Item -Recurse -Force $DestBin }
New-Item -ItemType Directory -Path $DestBin | Out-Null
$BinFiles = Get-ChildItem -Path "bin" -Filter "*.bin" -File
if ($BinFiles.Count -eq 0) {
    throw "No bin/*.bin checkpoints found to bundle."
}
Copy-Item -Force $BinFiles.FullName $DestBin
Write-Host "  Copied $($BinFiles.Count) checkpoint file(s) from bin\."

foreach ($Extra in @("launch.bat", "README.md")) {
    if (Test-Path $Extra) {
        Copy-Item -Force $Extra (Join-Path $DistDir $Extra)
    }
}

Write-Host "[5/6] Smoke-testing built AlphaLanguage.exe..."
Push-Location $DistDir
try {
    if (Test-Path "bin\alpha_lex2k.bin") {
        & $ExePath --mode lex2k --eval-only --no-input-prompt --no-notif
    } else {
        & $ExePath --help
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Smoke test failed with exit code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}
Write-Host "  Smoke test PASSED."

Write-Host "[6/6] Packing '$OutZip' (Zip64) and verifying PyTorch inside archive..."
$env:AL_DIST_DIR = $DistDir
$env:AL_OUT_ZIP = Join-Path (Get-Location).Path $OutZip
$env:AL_EXPECT_CUDA = if ($ExpectCuda) { "1" } else { "0" }

$ZipCode = @'
import os
import sys
import zipfile

dist_dir = os.environ["AL_DIST_DIR"]
out_zip = os.environ["AL_OUT_ZIP"]
expect_cuda = os.environ["AL_EXPECT_CUDA"] == "1"

if os.path.exists(out_zip):
    os.remove(out_zip)

root_name = os.path.basename(os.path.normpath(dist_dir))
file_count = 0
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
    for dirpath, _, filenames in os.walk(dist_dir):
        for fn in filenames:
            full_path = os.path.join(dirpath, fn)
            rel_path = os.path.relpath(full_path, dist_dir)
            arcname = os.path.join(root_name, rel_path).replace("\\", "/")
            zf.write(full_path, arcname)
            file_count += 1

zip_mb = os.path.getsize(out_zip) / (1024 * 1024)
print(f"Created '{out_zip}' ({file_count} files, {zip_mb:.1f} MB)")
if zip_mb < 150.0:
    sys.exit(f"ERROR: Release zip is too small ({zip_mb:.1f} MB < 150 MB). PyTorch likely missing!")

with zipfile.ZipFile(out_zip, "r") as zf:
    infos = zf.infolist()

torch_infos = [i for i in infos if "/torch/" in i.filename.lower()]
torch_mb = sum(i.file_size for i in torch_infos) / (1024 * 1024)
dll_cnt = sum(1 for i in torch_infos if i.filename.lower().endswith(".dll"))
names_lower = {i.filename.lower() for i in infos}
has_cpu = any(n.endswith("/torch/lib/torch_cpu.dll") for n in names_lower)
has_cuda = any(n.endswith("/torch/lib/torch_cuda.dll") for n in names_lower)

print(f"Inside zip: torch={torch_mb:.1f} MB ({dll_cnt} dlls), torch_cpu.dll={has_cpu}, torch_cuda.dll={has_cuda}")
if torch_mb < 200.0 or not has_cpu:
    sys.exit("ERROR: Zip archive is missing bundled PyTorch libraries!")
if expect_cuda and not has_cuda:
    sys.exit("ERROR: Expected CUDA build, but torch_cuda.dll is missing inside zip!")
if zip_mb > 2000.0:
    print("WARNING: Zip exceeds 2 GB (GitHub Release single-asset limit is 2 GiB). Consider building with CPU-only venv_release if uploading directly.")
print("ZIP verification PASSED.")
'@
Invoke-PythonCode -Exe $PythonExe -Code $ZipCode

if ($LASTEXITCODE -ne 0) {
    throw "Zip packaging or verification failed."
}

Write-Host "`nDone! Ready for release v0.19.1: $OutZip"