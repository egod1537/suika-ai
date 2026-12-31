# Compare an existing read-only capture set against a running local Classic game.
[CmdletBinding()]
param(
    [string]$References = (Join-Path $PSScriptRoot '../../build/classic-check/original'),
    [string]$Reports = (Join-Path $PSScriptRoot '../../build/classic-check/reports'),
    [string]$Container = 'suika-classic-web',
    [string]$Baseline,
    [Nullable[double]]$MaxOriginalLossPP,
    [Nullable[double]]$MaxWebChangePP
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = (Get-Item -LiteralPath $References).FullName
if (-not (Test-Path -LiteralPath (Join-Path $root 'aim2.png') -PathType Leaf)) {
    throw 'Expected the Classic gameplay captures including aim2.png in -References'
}
$web = docker inspect --type container $Container | ConvertFrom-Json
if (-not $web.State.Running) { throw 'Start the Classic web server first' }
$reportsDir = [System.IO.Directory]::CreateDirectory($Reports).FullName
$pythonSource = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../python')).Path
$name = 'classic-' + [guid]::NewGuid().ToString('N')
$image = 'suika-vm-compare:local'
$mounts = @()
$options = @()
if ($Baseline) {
    $baselineDir = (Resolve-Path -LiteralPath $Baseline).Path
    $mounts += @('--mount', "type=bind,source=$baselineDir,target=/baseline,readonly")
    $options += @('--baseline', '/baseline')
}
if ($PSBoundParameters.ContainsKey('MaxOriginalLossPP')) {
    $options += @('--max-original-loss-pp', ([double]$MaxOriginalLossPP).ToString([cultureinfo]::InvariantCulture))
}
if ($PSBoundParameters.ContainsKey('MaxWebChangePP')) {
    $options += @('--max-web-change-pp', ([double]$MaxWebChangePP).ToString([cultureinfo]::InvariantCulture))
}
if (-not (docker image ls --quiet --filter "reference=$image")) {
    docker build -f (Join-Path $PSScriptRoot 'Check.Dockerfile') -t $image $PSScriptRoot
    if ($LASTEXITCODE -ne 0) { throw 'Could not build the local comparison image' }
}

$view = if ($Baseline) { 'comparison/index.html' } else { 'index.html' }
Write-Output (Join-Path $reportsDir "$name/$view")
$PSNativeCommandUseErrorActionPreference = $false
docker run --rm --network "container:$Container" --read-only --cap-drop ALL `
    --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,size=192m `
    --shm-size 128m --cpus 0.65 --memory 580m --env OPENBLAS_NUM_THREADS=1 `
    --env PYTHONPATH=/benchmark --mount "type=bind,source=$pythonSource,target=/benchmark,readonly" `
    --mount "type=bind,source=$PSScriptRoot,target=/check,readonly" `
    --mount "type=bind,source=$root,target=/references,readonly" `
    --mount "type=bind,source=$reportsDir,target=/reports" `
    @mounts $image python -m classic_benchmark capture /check/classic-scenes.json "/reports/$name" `
    --references /references --port 8778 @options
exit $LASTEXITCODE
