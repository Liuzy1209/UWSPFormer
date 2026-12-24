"""Reconstruct PAN-aligned hyperspectral images."""

import argparse
from pathlib import Path

import numpy as np

from configs import load_config
from datasets import build_dataset
from uwspformer import DataConsistencyReconstruction

from .predict import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON configuration file.")
    parser.add_argument("--input", type=Path, help="Paired .npz file or directory.")
    parser.add_argument("--output", type=Path, help="Directory for reconstructed CHW .npy files.")
    parser.add_argument("--device", help="PyTorch device, for example cpu or cuda.")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.input is not None:
            config["data"]["path"] = args.input
        device = args.device or config["runtime"]["device"]
        model = DataConsistencyReconstruction(**config["model"]).to(device).eval()
        dataset = build_dataset(config["data"], scale=model.scale, seed=config["runtime"]["seed"])
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=True)
        for index in range(len(dataset)):
            sample = dataset[index]
            reconstruction = predict(model, sample, device=device)
            if args.output is not None:
                target = args.output / f"{sample['name']}.npy"
                with target.open("xb") as output:
                    np.save(output, reconstruction.numpy(), allow_pickle=False)
            print(f"{sample['name']} shape={tuple(reconstruction.shape)}")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
