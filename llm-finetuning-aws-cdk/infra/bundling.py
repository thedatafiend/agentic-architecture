"""Assemble the code bundles the SageMaker jobs consume, at synth time.

Two bundles, because the two job types load code differently:

* Training wants a gzipped tarball at `sagemaker_submit_directory`; the training
  toolkit downloads and unpacks it, then runs `sagemaker_program` from its root.
* Processing wants a plain S3 prefix, mounted as a read-only input channel.

Both need `common/`, so rather than duplicating pii.py and policy.py into two
trees (and watching them drift), this module copies the shared package into each
bundle at build time. `src/` stays the single source of truth.

Running at synth means `cdk deploy` alone is enough -- no separate build step to
forget before deploying, and no stale tarball silently shipping last week's
training script.
"""

from __future__ import annotations

import shutil
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"
BUILD = PROJECT_ROOT / ".build"

TRAINING_BUNDLE = BUILD / "training"
PROCESSING_BUNDLE = BUILD / "processing"


def _copy_tree(source: Path, destination: Path) -> None:
    """Copy a source subtree, leaving build artifacts behind.

    `ignore` filters during the walk rather than after, so a stale .pyc compiled
    against a different Python never reaches a bundle and confuses the container
    into importing it instead of the .py beside it.
    """
    if not source.exists():
        raise FileNotFoundError(f"Expected source directory {source} to exist")
    shutil.copytree(
        source,
        destination,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store"),
    )


def build_training_bundle() -> Path:
    """Produce `.build/training/sourcedir.tar.gz` and return its path.

    Tarball layout (the training toolkit unpacks this into the container's
    working directory):

        train.py
        requirements.txt
        common/{__init__,pii,policy}.py
        inference/{inference.py,requirements.txt}

    `inference/` rides along so train.py can copy the handler into the model
    artifact's `code/` directory -- that is what makes the produced model.tar.gz
    directly deployable to an endpoint with no repack step.
    """
    staging = TRAINING_BUNDLE / "sourcedir"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    _copy_tree(SRC / "training", staging)
    _copy_tree(SRC / "common", staging / "common")
    _copy_tree(SRC / "inference", staging / "inference")

    tarball = TRAINING_BUNDLE / "sourcedir.tar.gz"
    if tarball.exists():
        tarball.unlink()

    with tarfile.open(tarball, "w:gz") as archive:
        for path in sorted(staging.rglob("*")):
            # recursive=False is load-bearing: tarfile.add descends into
            # directories by default, so without it every file is written once
            # for its parent directory's entry and again for its own.
            archive.add(path, arcname=str(path.relative_to(staging)), recursive=False)

    shutil.rmtree(staging)
    return tarball


def build_processing_bundle() -> Path:
    """Produce `.build/processing/` and return it.

    Uploaded unzipped; the processing container mounts the whole prefix at
    /opt/ml/processing/input/code, so both entry points and `common/` land
    beside each other on the same importable path.
    """
    if PROCESSING_BUNDLE.exists():
        shutil.rmtree(PROCESSING_BUNDLE)
    PROCESSING_BUNDLE.mkdir(parents=True)

    _copy_tree(SRC / "processing", PROCESSING_BUNDLE / "processing")
    _copy_tree(SRC / "evaluation", PROCESSING_BUNDLE / "evaluation")
    _copy_tree(SRC / "common", PROCESSING_BUNDLE / "common")

    for cache in PROCESSING_BUNDLE.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)

    return PROCESSING_BUNDLE


def build_all() -> tuple[Path, Path]:
    BUILD.mkdir(exist_ok=True)
    return build_training_bundle(), build_processing_bundle()
