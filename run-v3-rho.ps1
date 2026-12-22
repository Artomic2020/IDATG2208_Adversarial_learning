[CmdletBinding()]
param(
    [int[]]$Seeds = @(42),
    [ValidateRange(0.000000001, 0.019999999)]
    [double]$LowRho = 0.01,
    [ValidateRange(0.020000001, 1.0)]
    [double]$HighRho = 0.04,
    [string]$Trainer = (Join-Path $PSScriptRoot 'ResNet18CIFAR_PGD_compare.py'),
    [string]$Python = 'python',
    [string]$OutputRoot = (Join-Path $PSScriptRoot 'results/v3-rho'),
    [string]$RhoFlag,
    [switch]$DryRun
)

$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false

if (!(Test-Path -LiteralPath $Trainer -PathType Leaf)) {
    throw "Training script not found at '$Trainer'. Pass its path with -Trainer."
}
$Trainer = (Resolve-Path -LiteralPath $Trainer -ErrorAction Stop).ProviderPath
$pythonCommand = Get-Command -Name $Python -CommandType Application -ErrorAction Stop |
    Select-Object -First 1
$Python = $pythonCommand.Source

$helpOutput = & $Python $Trainer --help 2>&1
if ($LASTEXITCODE -ne 0) {
    $helpOutput | Write-Host
    throw 'The training script could not report its command-line options. Check the active Python environment.'
}
$helpText = $helpOutput | Out-String
if (!$RhoFlag) {
    $RhoFlag = [regex]::Match(
        $helpText, '(?<![\w-])--(?:rho|spiking-rho|spike-rho)(?=[\s=,\]]|$)'
    ).Value
}
if (!$RhoFlag -or $helpText -notmatch (
    '(?<![\w-])' + [regex]::Escape($RhoFlag) + '(?=[\s=,\]]|$)'
)) {
    throw 'No supported rho option found. Run the trainer with --help and pass its threshold option via -RhoFlag.'
}

$datasets = [ordered]@{
    cifar100 = '32.94'
    svhn = '49.14'
}
$culture = [System.Globalization.CultureInfo]::InvariantCulture
$sweep = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fffffff', $culture)
$sweepDir = Join-Path $OutputRoot $sweep

foreach ($dataset in $datasets.Keys) {
    foreach ($seed in ($Seeds | Select-Object -Unique)) {
        foreach ($rho in @($LowRho, $HighRho)) {
            $rhoText = $rho.ToString('0.#########', $culture)
            $runDir = Join-Path $sweepDir "$dataset/seed$seed/rho-$rhoText"
            $trainArgs = @(
                '-u'
                $Trainer
                '--dataset', $dataset
                '--method', 'spiking'
                '--seed', "$seed"
                '--training-minutes', $datasets[$dataset]
                '--epochs', '100'
                '--eval-eps', '8'
                '--eval-step-size', '2'
                $RhoFlag, $rhoText
                '--output-dir', $runDir
            )

            Write-Host "$dataset | seed $seed | rho $rhoText | $($datasets[$dataset]) training minutes"
            if ($DryRun) {
                $displayArgs = $trainArgs | ForEach-Object {
                    if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
                }
                Write-Host ('"' + $Python + '" ' + ($displayArgs -join ' '))
                continue
            }

            New-Item -ItemType Directory -Path $runDir -Force -ErrorAction Stop | Out-Null
            $logPath = Join-Path $runDir 'train.log'
            & $Python @trainArgs 2>&1 | Tee-Object -FilePath $logPath -ErrorAction Stop
            if ($LASTEXITCODE -ne 0) {
                throw "Training exited with code $LASTEXITCODE. See '$logPath'."
            }
        }
    }
}