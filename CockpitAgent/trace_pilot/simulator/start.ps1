param(
    [ValidateRange(1,65535)][int]$Port = 18767,
    [switch]$Foreground,
    [switch]$Open,
    [switch]$Stop,
    [switch]$WithModel,
    [string]$PythonExe,
    [string]$LlamaServer,
    [int]$GpuLayers = 99
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$runtime = Join-Path $root 'trace_pilot/runtime/simulator-dashboard'
$address = "http://127.0.0.1:$Port/"

function Get-CockpitHealth {
    try {
        $request = [Net.WebRequest]::Create($address + 'api/health')
        $request.Proxy = $null
        $request.Timeout = 1200
        $request.ReadWriteTimeout = 1200
        $response = $request.GetResponse()
        try {
            $reader = [IO.StreamReader]::new($response.GetResponseStream())
            $data = $reader.ReadToEnd() | ConvertFrom-Json
            if ($data.service -eq 'cockpit-simulator-v2' -and $data.status -eq 'ready') { return $data }
        } finally { $response.Close() }
    } catch { return $null }
}

$health = Get-CockpitHealth
if ($health -and !$health.media_available -and !$PSBoundParameters.ContainsKey('Port')) {
    # A running pre-media server keeps its in-memory sessions until explicitly stopped.
    $Port = 18768
    $address = "http://127.0.0.1:$Port/"
    Write-Warning "An older simulator is running on 18767. Keeping its sessions and using $address"
    $health = Get-CockpitHealth
}
if ($Stop) {
    if (!$health) { Write-Output "No simulator at $address"; return }
    if ($health.managed -eq $false) { throw "Use Ctrl+C in the foreground terminal." }
    $marker = Join-Path $runtime "stop-$([int]$health.pid)"
    if (!(Test-Path -LiteralPath $runtime)) { throw "Use Ctrl+C in the foreground terminal." }
    New-Item -ItemType File -Path $marker -Force | Out-Null
    for ($i=0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 200
        if (!(Test-Path -LiteralPath $marker)) { Write-Output "Stopped $address"; return }
    }
    throw "The service did not stop. For a foreground server, use Ctrl+C in its terminal."
}
if ($health) {
    if (!$health.media_available) {
        throw "An older simulator is running at $address. Select another -Port for the media extension."
    }
    if ($WithModel -and !$health.model_available) {
        throw "An offline simulator is running. Use -Stop first or select another -Port."
    }
    Write-Output "Already running at $address"
    if ($Open) { Start-Process -FilePath $address }
    return
}
$probe = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $Port)
try {
    $probe.ExclusiveAddressUse = $true
    $probe.Start()
} catch {
    if (!$Open) { throw "Port $Port is in use. Specify another -Port." }
    $probe = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
    $probe.Start()
    $Port = $probe.LocalEndpoint.Port
    $address = "http://127.0.0.1:$Port/"
    Write-Warning "Default port is busy. Using $address"
} finally { $probe.Stop() }
if (-not $PythonExe) {
    $existingEnv = Join-Path $env:USERPROFILE 'Desktop/car-bench-main/.venv/Scripts/python.exe'
    $bundled = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
    $PythonExe = if (Test-Path -LiteralPath $existingEnv) { $existingEnv }
                 elseif (Get-Command python -ErrorAction SilentlyContinue) { 'python' } else { $bundled }
}
$launchArgs = @('-X', 'utf8', '-B', '-u', '-m', 'trace_pilot.simulator', '--port', $Port)
if ($WithModel) { $launchArgs += @('--with-model', '--gpu-layers', $GpuLayers) }
if ($LlamaServer) { $launchArgs += @('--llama-server', $LlamaServer) }

if ($Foreground) {
    Push-Location -LiteralPath $root
    try {
        & $PythonExe @launchArgs
        if ($LASTEXITCODE) { throw "Simulator exited with code $LASTEXITCODE." }
    } finally { Pop-Location }
    return
}

New-Item -ItemType Directory -Path $runtime -Force | Out-Null
$log = Join-Path $runtime "server-$Port"
$launchArgs += '--managed'
$quoted = $launchArgs | ForEach-Object { '"' + $_ + '"' }
$process = Start-Process -FilePath $PythonExe -ArgumentList $quoted -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput "$log.log" -RedirectStandardError "$log.err.log" -PassThru
$deadline = (Get-Date).AddSeconds($(if ($WithModel) { 150 } else { 20 }))
do {
    Start-Sleep -Milliseconds 250
    $health = Get-CockpitHealth
    if ($health) {
        Write-Output "Cockpit simulator ready at $address"
        if ($Open) { Start-Process -FilePath $address }
        return
    }
    if ($process.HasExited) { break }
} while ((Get-Date) -lt $deadline)
Get-Content -LiteralPath "$log.err.log" -Tail 12 -Encoding UTF8
throw "Simulator startup failed. See $log.err.log"
