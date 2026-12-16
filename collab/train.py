"""Launch the existing SANA VTON trainer with Colab paths and runtime options."""

import argparse
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "collab/config.yaml"
TRAIN_VALUE_OPTIONS = (
    "device", "progress", "max_steps", "batch_size", "limit", "learning_rate",
    "noisy_size", "person_size", "garment_size", "attention_loss_weight",
    "validate_every", "validation_inference_steps",
)


def read_mapping(value, name, allowed_keys):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a YAML mapping.")
    unknown = value.keys() - allowed_keys
    if unknown:
        raise ValueError(f"Unknown keys in {name}: {', '.join(sorted(map(str, unknown)))}")
    return value


def repo_path(value):
    return ROOT / Path(value).expanduser()


def input_file(value, name):
    path = repo_path(value)
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")
    return path


def resolve_latent_cache(source, download_dir, *, dry_run):
    if not source.startswith(("https://", "http://")):
        return input_file(source, "Latent cache")

    # Use the full URL as the cache key, without printing it to the notebook.
    digest = hashlib.sha256(source.encode()).hexdigest()
    path = download_dir / f"{digest}.h5"
    if dry_run or path.is_file():
        return path

    import h5py

    download_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading latent cache to {path}", flush=True)
    with TemporaryDirectory(dir=download_dir) as temp_dir:
        pending = Path(temp_dir) / path.name
        with urlopen(source, timeout=60) as response, pending.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if not h5py.is_hdf5(pending):
            raise ValueError("The cache URL must serve an HDF5 file. For a Drive share link, mount Drive and use its file path.")
        pending.replace(path)
    return path


def build_command(config, *, dry_run, init_from_override=None):
    config = read_mapping(config, "run config", {
        "model_config", "init_from", "native_checkpoint", "data", "output", "hf_home", "train",
    })
    data = read_mapping(config.get("data", {}), "data", {"manifest", "latent_cache", "validation_cache", "download_dir"})
    train = read_mapping(config.get("train", {}), "train", {*TRAIN_VALUE_OPTIONS, "attention_loss", "no_compile", "validate"})

    model_config, init_from = config.get("model_config"), config.get("init_from")
    if init_from_override is not None:
        model_config, init_from = None, init_from_override
    if bool(model_config) == bool(init_from):
        raise ValueError("Set exactly one of model_config or init_from.")
    if not config.get("output"):
        raise ValueError("Set output to the directory for checkpoints and loss plots.")
    if not (data.get("manifest") or data.get("latent_cache")):
        raise ValueError("Set data.latent_cache or data.manifest.")

    command = [sys.executable, "-u", "-m", "sana_vton.train"]
    if model_config:
        command.extend(["--config", str(input_file(model_config, "Model config"))])
    else:
        command.extend(["--init-from", str(input_file(init_from, "VTON checkpoint"))])
    if config.get("native_checkpoint"):
        command.extend(["--native-checkpoint", str(input_file(config["native_checkpoint"], "NVlabs checkpoint"))])
    command.extend(["--output", str(repo_path(config["output"]))])

    if data.get("manifest"):
        command.extend(["--manifest", str(input_file(data["manifest"], "Manifest"))])
    directory = repo_path(data.get("download_dir") or "/content/sana-vton-cache")
    for key in ("latent_cache", "validation_cache"):
        if data.get(key):
            cache = resolve_latent_cache(data[key], directory, dry_run=dry_run)
            command.extend([f"--{key.replace('_', '-')}", str(cache)])

    for key in TRAIN_VALUE_OPTIONS:
        if train.get(key) is not None:
            command.extend([f"--{key.replace('_', '-')}", str(train[key])])
    for key in ("attention_loss", "no_compile", "validate"):
        if train.get(key) is not None and type(train[key]) is not bool:
            raise ValueError(f"train.{key} must be true, false, or null.")
    if train.get("attention_loss") is not None:
        command.append("--attention-loss" if train["attention_loss"] else "--no-attention-loss")
    if train.get("validate") is not None:
        command.append("--validate" if train["validate"] else "--no-validate")
    if train.get("no_compile"):
        command.append("--no-compile")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-config", type=Path, default=DEFAULT_CONFIG, help="Colab YAML file")
    parser.add_argument("--init-from", type=Path, help="Resume from a VTON checkpoint, overriding the run config")
    parser.add_argument("--dry-run", action="store_true", help="Print the training command without running it")
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="Training overrides after --")
    args = parser.parse_args()
    extra = args.train_args
    if extra:
        if extra[0] != "--":
            parser.error("Put trainer arguments after --.")
        extra = extra[1:]

    try:
        with args.run_config.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        command = build_command(config, dry_run=args.dry_run, init_from_override=args.init_from) + extra
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))
    env = os.environ.copy()
    if config.get("hf_home"):
        env["HF_HOME"] = str(repo_path(config["hf_home"]))

    print(shlex.join(command), flush=True)
    if not args.dry_run:
        return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
