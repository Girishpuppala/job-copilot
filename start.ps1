# Starts Job Copilot: the backend and the frontend (port 3000), each in its own window.
# The backend port comes from NEXT_PUBLIC_API_URL in frontend\.env.local (default 8000), so both always agree.
# First run installs dependencies. Usage:  .\start.ps1

$root = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is not installed. Install it with:" -ForegroundColor Red
    Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    exit 1
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host "Node.js (npm) is not installed. Get it from https://nodejs.org" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path "$root\backend\.env")) {
    Copy-Item "$root\backend\.env.example" "$root\backend\.env"
    Write-Host "Created backend\.env. Open it and paste your ANTHROPIC_API_KEY, then run .\start.ps1 again." -ForegroundColor Yellow
    notepad "$root\backend\.env"
    exit 0
}
if (-not (Test-Path "$root\frontend\.env.local")) {
    Copy-Item "$root\frontend\.env.example" "$root\frontend\.env.local"
}

# Use the port the frontend is set to call (change it in frontend\.env.local if 8000 is taken on your PC).
$port = 8000
$apiLine = Get-Content "$root\frontend\.env.local" | Where-Object { $_ -match '^NEXT_PUBLIC_API_URL=.*:(\d+)' } | Select-Object -First 1
if ($apiLine -and $apiLine -match ':(\d+)\s*$') { $port = [int]$Matches[1] }

Write-Host "Installing backend dependencies..." -ForegroundColor Cyan
Push-Location "$root\backend"; uv sync; Pop-Location

if (-not (Test-Path "$root\frontend\node_modules")) {
    Write-Host "Installing frontend dependencies (first run only)..." -ForegroundColor Cyan
    Push-Location "$root\frontend"; npm install; Pop-Location
}

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\backend'; uv run uvicorn app.main:app --reload --port $port"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\frontend'; npm run dev"

Write-Host ""
Write-Host "Backend:  http://localhost:$port/api/health" -ForegroundColor Green
Write-Host "App:      http://localhost:3000  (opens in a few seconds)" -ForegroundColor Green
Start-Sleep -Seconds 6
Start-Process "http://localhost:3000"
