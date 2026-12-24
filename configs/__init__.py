"""Shared JSON configuration for training and inference."""

import json
from importlib.resources import files
from pathlib import Path


def load_config(path=None):
    """Load defaults, then apply the sections supplied by a user config.

    Paths in a user config are relative to that config file. A null data
    path selects the synthetic dataset.
    """
    settings = json.loads(files(__package__).joinpath("default.json").read_text(encoding="utf-8"))
    if path is None:
        return settings

    path = Path(path).resolve()
    incoming = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(incoming, dict):
        raise ValueError("The configuration must be a JSON object.")
    for section, values in incoming.items():
        if section not in settings or not isinstance(values, dict):
            raise ValueError(f"Invalid configuration section {section!r}.")
        unknown = values.keys() - settings[section].keys()
        if unknown:
            raise ValueError(f"Unknown fields in {section!r}: {', '.join(sorted(unknown))}")
        settings[section].update(values)
    if settings["data"]["path"] is not None:
        settings["data"]["path"] = str(path.parent / settings["data"]["path"])
    return settings
