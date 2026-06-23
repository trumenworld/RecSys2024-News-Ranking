# Demo Baseline Result

Dataset: `ebnerd_demo`

Run commands:

```powershell
.\run_local.ps1 -Task preprocess-demo
.\run_local.ps1 -Task train-demo -Gpu -1
.\run_local.ps1 -Task evaluate-demo -Gpu -1
```

Configuration:

- Config: `config/DIN_ebnerd_demo_x1_tuner_config_01.yaml`
- Model: DIN
- Device: CPU
- Pretrained image/text artifacts: disabled for demo run
- Train samples after candidate explode: 278,139
- Validation samples after candidate explode: 304,915

Validation result:

```json
{
  "logloss": 0.27197573151690213,
  "AUC": 0.6875417775409471,
  "avgAUC": 0.7033804031948816,
  "MRR": 0.47361384345988644,
  "NDCG(k=5)": 0.5300221134246706
}
```

Current checkpoint re-evaluation with full ranking metrics:

```json
{
  "logloss": 0.2750095728218906,
  "AUC": 0.6875884732281369,
  "avgAUC": 0.7066485267935221,
  "MRR": 0.4760603755059685,
  "NDCG(k=5)": 0.5339871407463754,
  "NDCG(k=10)": 0.5802278534830376
}
```

Notes:

- This is a lightweight demo run, not the official large baseline result.
- The original RecZoo README result uses the large dataset and pretrained image/text artifact features.
