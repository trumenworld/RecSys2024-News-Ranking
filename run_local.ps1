param(
    [ValidateSet("check", "preprocess", "preprocess-demo", "train", "train-demo", "evaluate-demo", "submit")]
    [string]$Task = "check",
    [string]$Gpu = "-1",
    [string]$ExpId = ""
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$CodexPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if (Test-Path $CodexPython) {
    $Python = $CodexPython
} else {
    $Python = "python"
}

$Deps = Join-Path $Root ".deps"
if (Test-Path $Deps) {
    if ($env:PYTHONPATH) {
        $env:PYTHONPATH = "$Deps;$env:PYTHONPATH"
    } else {
        $env:PYTHONPATH = $Deps
    }
}

switch ($Task) {
    "check" {
            & $Python -c "import fuxictr, numpy, pandas, polars, pyarrow, torch; print('fuxictr', fuxictr.__version__); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('polars', polars.__version__); print('pyarrow', pyarrow.__version__); print('torch', torch.__version__)"
    }
    "preprocess" {
        $EbnerdDir = Join-Path $Root "data\Ebnerd"
        if (-not (Test-Path $EbnerdDir)) {
            throw "Missing data\Ebnerd. Download EB-NeRD and place parquet files there first."
        }
        $PrepScript = Join-Path $EbnerdDir "prepare_data_v1.py"
        if (-not (Test-Path $PrepScript)) {
            Copy-Item -LiteralPath (Join-Path $Root "data\prepare_data_v1.py") -Destination $PrepScript
        }
        Push-Location $EbnerdDir
        try {
            & $Python prepare_data_v1.py
        } finally {
            Pop-Location
        }
    }
    "preprocess-demo" {
        Push-Location (Join-Path $Root "data")
        try {
            & $Python prepare_data_demo.py
        } finally {
            Pop-Location
        }
    }
    "train" {
        & $Python run_param_tuner.py --config config/DIN_ebnerd_large_x1_tuner_config_01.yaml --gpu $Gpu
    }
    "train-demo" {
        & $Python run_param_tuner.py --config config/DIN_ebnerd_demo_x1_tuner_config_01.yaml --gpu $Gpu
    }
    "evaluate-demo" {
        & $Python evaluate_expid.py --config config/DIN_ebnerd_demo_x1_tuner_config_01 --expid DIN_ebnerd_demo_x1_001_91edbcfb --gpu $Gpu
    }
    "submit" {
        if (-not $ExpId) {
            throw "Please pass -ExpId, for example: .\run_local.ps1 -Task submit -ExpId DIN_ebnerd_large_x1_001_1860e41e -Gpu 0"
        }
        & $Python submit.py --config config/DIN_ebnerd_large_x1_tuner_config_01 --expid $ExpId --gpu $Gpu
    }
}
