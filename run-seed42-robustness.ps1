
#V1 herobustness sweep 'helper'. For each dataset and training method it finds or creates a baseline checkpoint 
#and then evaluates the checkpoints at two pertubation limits

$script = '.\ResNet18CIFAR_PGD_compare.py'
$budgets = @{ cifar100 = 32.94; svhn = 49.14 }

foreach ($dataset in 'cifar100', 'svhn') {
    foreach ($method in 'full', 'early', 'spiking') {
        $folder = ".\results\seed42-baselines\$dataset\$method"
        New-Item -ItemType Directory -Force -Path $folder | Out-Null

        $checkpoint = Get-ChildItem $folder -Filter '*_weights.pth' -File |
            Select-Object -First 1

        if (-not $checkpoint) {
            python $script --dataset $dataset --method $method --seed 42 `
                --training-minutes $budgets[$dataset] --epochs 100 --output-dir $folder
            if ($LASTEXITCODE -ne 0) { throw "Training failed for $dataset / $method" }

            $checkpoint = Get-ChildItem $folder -Filter '*_weights.pth' -File |
                Select-Object -First 1
            if (-not $checkpoint) { throw "No weights saved for $dataset / $method" } ## Reuse the baseline weights if they already exist.
        }
        # Evaluate the same weights at both perturbation limits.
        foreach ($eps in 4, 12) {
            $log = Join-Path $folder "train-eps8-eval-eps$eps.log"
            python $script --dataset $dataset --seed 42 `
                --eval-checkpoint $checkpoint.FullName --eval-eps $eps |
                Tee-Object -FilePath $log
            if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $dataset / $method at $eps/255" }
        }
    }
}
