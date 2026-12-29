param(
    [int]$Port = 18088,
    [string]$LlamaServer = (Join-Path $env:USERPROFILE 'Desktop/car-bench-main/external/minicpm-v4.7/b11719/llama-server.exe'),
    [string]$Model = (Join-Path $PSScriptRoot 'models/Qwen3-1.7B-Q4_K_M.gguf'),
    [int]$GpuLayers = 99,
    [int]$Slots = 1
)

$ErrorActionPreference = 'Stop'
if ($Slots -lt 1) { throw 'Slots must be positive.' }
$contextSize = 1024 * $Slots
$slotPath = Join-Path $PSScriptRoot "runtime/cli-$Port/slots"
New-Item -ItemType Directory -Path $slotPath -Force | Out-Null
& $LlamaServer -m $Model -ngl $GpuLayers -c $contextSize -np $Slots -b 128 -ub 128 --cache-ram 0 --no-context-shift --no-ui --slots --slot-save-path $slotPath --host 127.0.0.1 --port $Port -lv 3
exit $LASTEXITCODE
