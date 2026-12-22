$dataset = 'svhn'
$methods = 'spiking', 'early', 'full'
$stepSizes = 1, 2, 4

$checkpoints = @{
    spiking = '.\results\seed42-baselines\svhn\spiking\svhn_spiking_pgd10_seed42_rho0.02_budget49.14m_weights.pth'
    early   = '.\results\seed42-baselines\svhn\early\svhn_early_pgd3_seed42_budget49.14m_weights.pth'
    full    = '.\results\seed42-baselines\svhn\full\svhn_full_pgd10_seed42_budget49.14m_weights.pth'
}

foreach ($method in $methods) {
    $checkpoint = $checkpoints[$method]
    if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) {
        throw "Missing checkpoint for ${method}: $checkpoint"
    }
}

foreach ($stepSize in $stepSizes) {
    foreach ($method in $methods) {
        $checkpoint = $checkpoints[$method]
        $runDir = ".\results\$dataset\seed42\v2-baseline-step-$stepSize-255\$method"
        $logPath = Join-Path $runDir 'eval.log'
        New-Item -ItemType Directory -Force -Path $runDir | Out-Null

        Write-Host "$dataset / $method / step size $stepSize/255"
        python .\ResNet18CIFAR_PGD_compare.py `
            --dataset $dataset --method $method --seed 42 `
            --eval-checkpoint $checkpoint --eval-eps 8 --eval-step-size $stepSize `
            2>&1 | Tee-Object -FilePath $logPath

        if ($LASTEXITCODE -ne 0) {
            throw "Evaluation failed for $dataset / $method / $stepSize. See $logPath."
        }
    }
}