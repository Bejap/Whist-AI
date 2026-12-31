param(
    [Parameter(Mandatory = $true)][string]$ProjectDir,
    [Parameter(Mandatory = $true)][string]$FirstRunDir,
    [Parameter(Mandatory = $true)][string]$SecondRunDir,
    [Parameter(Mandatory = $true)][string]$PythonExe,
    [Parameter(Mandatory = $true)][string]$MonitorLog,
    [Parameter(Mandatory = $true)][string]$TrainingLog,
    [int]$PollSeconds = 15,
    [int]$MaxWaitSeconds = 21600,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
function Log([string]$message) {
    Add-Content -LiteralPath $MonitorLog -Value ((Get-Date -Format o) + ' ' + $message) -Encoding UTF8
}

try {
    if (-not (Test-Path -LiteralPath $ProjectDir -PathType Container)) { throw 'Project directory missing' }
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) { throw 'Python executable missing' }
    $firstCheckpoints = Join-Path $FirstRunDir 'checkpoints'
    if (-not (Test-Path -LiteralPath $firstCheckpoints -PathType Container)) { throw 'First checkpoints directory missing' }
    if (Test-Path -LiteralPath $SecondRunDir) { throw 'Second run directory already exists; refusing to overwrite' }
    $source = Join-Path $ProjectDir 'runs\ppo_batch_trial_nolo_01\checkpoints\episode_000003000_final_complete_20261227T180011264017Z.pt'
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw 'Nolo source checkpoint missing' }
    Set-Location -LiteralPath $ProjectDir
    Log 'WATCHING numeric run for normal final checkpoint'
    $deadline = (Get-Date).AddSeconds($MaxWaitSeconds)
    while ((Get-Date) -lt $deadline) {
        $final = Get-ChildItem -LiteralPath $firstCheckpoints -File | Where-Object { $_.Name -match '_final_(complete|deadline|requested|error)_' } | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
        if ($null -ne $final -and $final.Length -gt 0 -and ((Get-Date).ToUniversalTime() - $final.LastWriteTimeUtc).TotalSeconds -ge 10) {
            if ($final.Name -match '_final_(error|requested)_') { Log ('NOT_STARTED first run ended: ' + $final.Name); exit 2 }
            if (Test-Path -LiteralPath $SecondRunDir) { throw 'Second run directory appeared while waiting; refusing to overwrite' }
            if ($DryRun) { Log ('DRY_RUN_READY ' + $final.Name); exit 0 }
            Log ('STARTING nolo run after ' + $final.Name)
            $arguments = @('-u','-m','training.train_declarer_cardplay','--curriculum','general','--scenario-group','nolo','--objective','ppo-batch','--batch-episodes','32','--minibatch-size','256','--opponents','mixed','--deal-sampling','suitable','--resume',$source,'--run-dir',$SecondRunDir,'--seed','1700000000','--episodes','1000000','--update-epochs','2','--device','cpu','--memory-limit','80','--gpu-temperature-limit','80','--gpu-memory-limit','90','--checkpoint-seconds','1700','--max-seconds','9000')
            $argumentLine = ($arguments | ForEach-Object { '"' + $_.Replace('"', '\"') + '"' }) -join ' '
            $errorLog = $TrainingLog + '.stderr.log'
            if ((Test-Path -LiteralPath $TrainingLog) -or (Test-Path -LiteralPath $errorLog)) { throw 'Training logs already exist; refusing to overwrite' }
            $child = Start-Process -FilePath $PythonExe -ArgumentList $argumentLine -WorkingDirectory $ProjectDir -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput $TrainingLog -RedirectStandardError $errorLog
            $result = $child.ExitCode
            Log ('FINISHED nolo process exit=' + $result)
            exit $result
        }
        Start-Sleep -Seconds $PollSeconds
    }
    Log 'NOT_STARTED first run did not finish before monitor timeout'
    exit 3
} catch {
    Log ('ERROR ' + $_.Exception.Message)
    exit 1
}
