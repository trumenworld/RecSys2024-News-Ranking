import argparse
import gc
import logging
import os

os.chdir(os.path.dirname(os.path.realpath(__file__)))

import fuxictr_version
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import RankDataLoader
from fuxictr.pytorch.torch_utils import seed_everything
from fuxictr.utils import load_config, print_to_json, set_logger

import src


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="The generated config directory.")
    parser.add_argument("--expid", type=str, required=True, help="The experiment id to evaluate.")
    parser.add_argument("--gpu", type=int, default=-1, help="The gpu index, -1 for cpu.")
    args = vars(parser.parse_args())

    experiment_id = args["expid"]
    params = load_config(args["config"], experiment_id)
    params["gpu"] = args["gpu"]
    set_logger(params)
    logging.info("Params: " + print_to_json(params))
    seed_everything(seed=params["seed"])

    data_dir = os.path.join(params["data_root"], params["dataset_id"])
    params["train_data"] = os.path.join(data_dir, "train")
    params["valid_data"] = os.path.join(data_dir, "valid")
    params["test_data"] = None

    feature_map = FeatureMap(params["dataset_id"], data_dir)
    feature_map.load(os.path.join(data_dir, "feature_map.json"), params)

    model_class = getattr(src, params["model"])
    model = model_class(feature_map, **params)
    model.to(device=model.device)
    model.load_weights(model.checkpoint)

    _, valid_gen = RankDataLoader(feature_map, stage="train", **params).make_iterator()
    logging.info("****** Validation evaluation ******")
    valid_result = model.evaluate(valid_gen)
    logging.info("Validation result: " + print_to_json(valid_result))
    print(print_to_json(valid_result))
    del valid_gen
    gc.collect()
