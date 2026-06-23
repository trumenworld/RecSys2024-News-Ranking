from copy import deepcopy
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "config" / "DIN_ebnerd_demo_x1_tuner_config_01.yaml"
OUT_DIR = ROOT / "config" / "ablation"
FAST_OUT_DIR = ROOT / "config" / "ablation_fast"


ABLATIONS = {
    "no_user_profile": {
        "description": "Remove user profile/context features while keeping user_id and histories.",
        "disable_features": {
            "device_type",
            "is_sso_user",
            "gender",
            "postcode",
            "age",
            "is_subscriber",
        },
    },
    "no_time": {
        "description": "Remove publish/impression time features.",
        "disable_features": {
            "publish_days",
            "publish_hours",
            "impression_hour",
            "impression_weekday",
            "pulish_3day",
            "pulish_7day",
        },
    },
    "id_history_only": {
        "description": "Use only article_id and hist_id in DIN attention.",
        "disable_features": {
            "hist_cat",
            "hist_subcat1",
            "hist_sentiment",
            "hist_type",
        },
        "feature_specs": [[{"name": "hist_id", "feature_encoder": None}]],
        "din_sequence_field": [[("hist_id",)]],
        "din_target_field": [[("article_id",)]],
    },
    "no_text_tags": {
        "description": "Remove sparse article text/tag sequence features.",
        "disable_features": {
            "ner_clusters",
            "topics",
            "subcategory",
        },
    },
}


def set_dataset_id(config, dataset_id):
    old_dataset_id = config["dataset_id"]
    config["dataset_id"] = dataset_id
    config["dataset_config"] = {dataset_id: config["dataset_config"][old_dataset_id]}


def disable_features(config, dataset_id, names):
    feature_cols = config["dataset_config"][dataset_id]["feature_cols"]
    seen = set()
    for col in feature_cols:
        name = col.get("name")
        if name in names:
            col["active"] = False
            seen.add(name)
    missing = names - seen
    if missing:
        raise ValueError(f"Unknown feature names: {sorted(missing)}")


def make_config(ablation_name, rule, *, fast=False):
    with BASE_CONFIG.open("r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    config = deepcopy(config)
    suffix = f"fast_{ablation_name}" if fast else ablation_name
    dataset_id = f"ebnerd_demo_x1_ablate_{suffix}"
    set_dataset_id(config, dataset_id)
    disable_features(config, dataset_id, rule["disable_features"])

    tuner_space = config["tuner_space"]
    if fast:
        tuner_space["epochs"] = 2

    if "feature_specs" in rule:
        tuner_space["feature_specs"] = rule["feature_specs"]
    if "din_sequence_field" in rule:
        tuner_space["din_sequence_field"] = rule["din_sequence_field"]
    if "din_target_field" in rule:
        tuner_space["din_target_field"] = rule["din_target_field"]

    return config


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FAST_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ablation_name, rule in ABLATIONS.items():
        config = make_config(ablation_name, rule)
        output = OUT_DIR / f"DIN_demo_ablate_{ablation_name}.yaml"
        with output.open("w", encoding="utf-8") as f:
            yaml.dump(config, f, sort_keys=False, allow_unicode=True)
        print(f"Wrote {output.relative_to(ROOT)}")

        fast_config = make_config(ablation_name, rule, fast=True)
        fast_output = FAST_OUT_DIR / f"DIN_demo_ablate_fast_{ablation_name}.yaml"
        with fast_output.open("w", encoding="utf-8") as f:
            yaml.dump(fast_config, f, sort_keys=False, allow_unicode=True)
        print(f"Wrote {fast_output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
