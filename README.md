# UWSPFormer

UWSPFormer stands for Underwater Spatial-Clarity-Guided Pansharpening Transformer. This repository provides PyTorch code for the observation and data-consistency components of hyperspectral pansharpening.

- `uwspformer/` contains the optical operators and data-consistency model.
- `configs/` defines shared settings for training and inference.
- `datasets/` provides synthetic pairs and a loader for paired NumPy archives.
- `train/` fits the HSI and PAN step sizes. `inference/` reconstructs an HSI on the PAN grid.

```bash
python -m pip install -r requirements.txt
python -m train --config configs/default.json
python -m inference --config configs/default.json
```

Use `--input` to supply a paired `.npz` file or directory and `--output` on the inference command to save reconstructions. The array layout is documented in `datasets/paired.py`.
