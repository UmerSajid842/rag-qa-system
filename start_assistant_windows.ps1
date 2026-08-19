$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Virtual environment not found. Run .\install_windows.ps1 first."
}

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$api = Start-Process -FilePath $python -ArgumentList "-m uvicorn api:app --host 127.0.0.1 --port 8000" -WorkingDirectory $ProjectRoot -PassThru -WindowStyle Minimized
$ui = Start-Process -FilePath $python -ArgumentList "assistant_app.py" -WorkingDirectory $ProjectRoot -PassThru -WindowStyle Minimized

Start-Sleep -Seconds 4
Start-Process "http://127.0.0.1:7861"

Write-Host "Umer Work Assistant is running at http://127.0.0.1:7861" -ForegroundColor Green
Write-Host "API is running at http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "Close this window to leave the services running, or press Enter to stop both services." -ForegroundColor Yellow
[Console]::ReadLine() | Out-Null

if ($api -and -not $api.HasExited) { Stop-Process -Id $api.Id -Force }
if ($ui -and -not $ui.HasExited) { Stop-Process -Id $ui.Id -Force }
