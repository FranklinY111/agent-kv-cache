param(
    [int]$Port = 18765,
    [string]$PythonExe,
    [string]$LlamaServer,
    [string]$Model,
    [int]$GpuLayers = 99,
    [switch]$OpenMap
)

$ErrorActionPreference = 'Stop'
if (-not $PythonExe) {
    $existingEnv = Join-Path $env:USERPROFILE 'Desktop/car-bench-main/.venv/Scripts/python.exe'
    $PythonExe = if (Test-Path -LiteralPath $existingEnv) { $existingEnv } else { 'python' }
}
$launchArgs = @('-X', 'utf8', '-B', (Join-Path $PSScriptRoot 'server.py'), '--port', $Port, '--gpu-layers', $GpuLayers)
if ($LlamaServer) { $launchArgs += @('--llama-server', $LlamaServer) }
if ($Model) { $launchArgs += @('--model', $Model) }
if ($OpenMap) { $launchArgs += '--open-map' }

& $PythonExe @launchArgs
exit $LASTEXITCODE
