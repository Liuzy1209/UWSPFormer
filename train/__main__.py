"""Train data-consistency step sizes using paired observations."""

import argparse
import json
from pathlib import Path

from configs import load_config
from datasets import build_dataset
from uwspformer import DataConsistencyReconstruction

from .trainer import train_step_sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON configuration file.")
    parser.add_argument("--input", type=Path, help="Paired .npz file or directory.")
    parser.add_argument("--device", help="PyTorch device, for example cpu or cuda.")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-config", type=Path, help="Write the fitted model settings as JSON.")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        model = DataConsistencyReconstruction(**config["model"])
        if args.input is not None:
            config["data"]["path"] = args.input
        seed = config["runtime"]["seed"] if args.seed is None else args.seed
        dataset = build_dataset(config["data"], scale=model.scale, seed=seed)
        train = config["train"]
        for key in ("iterations", "learning_rate"):
            value = getattr(args, key)
            if value is not None:
                train[key] = value
        hsi_step, pan_step, loss = train_step_sizes(
            **train, seed=seed, dataset=dataset, model=model,
            device=args.device or config["runtime"]["device"],
        )
        if args.output_config is not None:
            model_settings = {**config["model"], "hsi_step": hsi_step, "pan_step": pan_step}
            with args.output_config.open("x", encoding="utf-8") as output:
                json.dump({"model": model_settings}, output, indent=2)
                output.write("\n")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"loss={loss:.6f} hsi_step={hsi_step:.4f} pan_step={pan_step:.4f}")


if __name__ == "__main__":
    main()
