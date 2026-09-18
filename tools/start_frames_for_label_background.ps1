$ErrorActionPreference = "Stop"

$packageRoot = $PSScriptRoot
$batchPath = Join-Path $packageRoot "run_frames_for_label.cmd"
$stdoutPath = Join-Path $packageRoot "frames_for_label_windows.log"
$stderrPath = Join-Path $packageRoot "frames_for_label_windows_error.log"
$pidPath = Join-Path $packageRoot "frames_for_label_windows.pid"

if (-not (Test-Path -LiteralPath $batchPath -PathType Leaf)) {
    Write-Error "Batch launcher not found: $batchPath"
    exit 2
}

$processPattern = "run_frames_for_label[.]cmd|harvest_dual_model_frames[.]py|harvest_true_mating_coverage[.]py|organize_frames_for_label[.]py"
$existing = @(
    Get-CimInstance Win32_Process |
        Where-Object {
            $_.CommandLine -and
            $_.CommandLine -match $processPattern -and
            $_.ProcessId -ne $PID
        }
)

if ($existing.Count -gt 0) {
    Write-Host "A frames-for-label process is already running. Nothing new was started."
    $existing |
        Select-Object ProcessId, Name, CommandLine |
        Format-List
    exit 0
}

Remove-Item -LiteralPath $stdoutPath, $stderrPath -Force -ErrorAction SilentlyContinue

# These package paths intentionally contain no spaces. Win32_Process.Create
# starts the worker through the Windows process service, so it is not owned by
# the SSH connection or a WSL terminal and continues after either disconnects.
$commandLine = "cmd.exe /d /c $batchPath 1>$stdoutPath 2>$stderrPath"
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $commandLine
    CurrentDirectory = $packageRoot
}

if ($result.ReturnValue -ne 0 -or -not $result.ProcessId) {
    Write-Error "Windows could not create the background process (return value $($result.ReturnValue))."
    exit 2
}

$result.ProcessId | Set-Content -LiteralPath $pidPath -Encoding ascii
Start-Sleep -Seconds 3

$startedProcess = Get-Process -Id $result.ProcessId -ErrorAction SilentlyContinue
if (-not $startedProcess) {
    Write-Host "The worker exited during startup."
    if (Test-Path -LiteralPath $stdoutPath) {
        Write-Host "--- output log ---"
        Get-Content -LiteralPath $stdoutPath -Tail 80
    }
    if (Test-Path -LiteralPath $stderrPath) {
        Write-Host "--- error log ---"
        Get-Content -LiteralPath $stderrPath -Tail 80
    }
    exit 1
}

Write-Host "Started the Windows background harvest."
Write-Host "Process ID: $($result.ProcessId)"
Write-Host "Output log: $stdoutPath"
Write-Host "Error log:  $stderrPath"
Write-Host "SSH and Wi-Fi may now disconnect; keep the PC awake."
