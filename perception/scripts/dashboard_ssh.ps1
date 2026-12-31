# Start from an interactive PowerShell session with a verified OpenSSH host.
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9.-]*$')]
    [string]$Destination,
    [switch]$TicketOnly
)

$ErrorActionPreference = 'Stop'
if ([Console]::IsOutputRedirected -or [Console]::IsInputRedirected) {
    throw 'Use a private interactive terminal. Do not redirect ticket output.'
}
$command = 'cd ~/proj/suika-ai-p1/perception && export SUIKA_RUNTIME=$HOME/proj/suika-ai/runtime && .venv/bin/python -m research_dashboard ticket'
$options = @('-t', '-o', 'StrictHostKeyChecking=yes', '-o', 'ExitOnForwardFailure=yes', '-o', 'ForwardAgent=no', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3')
if (-not $TicketOnly) {
    $options += @('-L', '127.0.0.1:8782:127.0.0.1:8782')
    $command += ' && read -r reply'
    Write-Host 'Open http://127.0.0.1:8782/ after signing in to SSH.'
    Write-Host 'Use the one-time code below within 120 seconds. Press Enter here to close the tunnel.'
} else {
    Write-Host 'Use the new one-time code within 120 seconds in your existing SSH tunnel.'
}
& ssh.exe @options $Destination $command
if ($LASTEXITCODE -ne 0) {
    throw "SSH ended with exit code $LASTEXITCODE"
}
