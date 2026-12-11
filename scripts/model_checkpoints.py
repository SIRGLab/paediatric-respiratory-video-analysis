"""Save optional historical benchmark checkpoints atomically."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib


def save_option():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-checkpoints", action="store_true")
    return parser.parse_args().save_checkpoints


def save(directory, name, payload):
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump(payload, temporary)
        os.replace(temporary, directory / name)
    finally:
        if temporary.exists():
            temporary.unlink()
