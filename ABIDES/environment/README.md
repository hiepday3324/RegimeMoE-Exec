# Snapshot of the `abides` environment

Captured on 2026-10-23 (Asia/Saigon) for Linux x86_64 / WSL2, Python
3.8.19, and the Conda PyTorch 2.4.1 CUDA 12.4 build.

This saves the current package versions and a reconstruction recipe. The source
environment has overlapping Conda/pip metadata and mixed package files, so a
package export cannot reproduce every installed file exactly. The recipe below
preserves the inspected runtime versions where possible; it has **not yet been
tested by installing a fresh environment**. The original environment was not
changed.

| File | Purpose |
| --- | --- |
| `conda-linux-64.explicit.txt` | 156 exact Conda artifacts, including Python, native libraries and CUDA, with SHA-256 checksums. |
| `requirements-pip.txt` | 87 pinned pip packages to install over that Conda environment, including the original pip/build tools. |
| `requirements-observed.txt` | Audit of all 147 external Python distributions reported by pip. Some reported versions are stale; **do not install this file**. |
| `snapshot.json` | Import checks, duplicate metadata, local package paths, source revision and validation results. |

## Recreate on Linux x86_64 or WSL2

Share this repository's current source and required checkpoints as well as these
files. There were uncommitted changes when the snapshot was taken; checking out
only the commit recorded in `snapshot.json` will not include those changes.

Run from the repository root, using a new environment name:

```bash
conda create --name abides-repro --file ABIDES/environment/conda-linux-64.explicit.txt
conda activate abides-repro

# Gym 0.18 and pomegranate 0.14 need these older build tools.
python -m pip install --no-deps "pip==24.0" "setuptools==57.5.0" "wheel==0.37.1" "Cython==0.29.37"
python -m pip install --no-deps --no-build-isolation -r ABIDES/environment/requirements-pip.txt

python ABIDES/check_execution_device.py --device cpu
python ABIDES/benchmark_xu2025_baseline.py --help
python -m pip check
```

Use `--no-deps` to retain the captured versions despite the existing dependency
conflicts. This reconstructs an existing research environment; it does not resolve
its dependency conflicts. Source builds may require a C/C++ compiler. The pip
layer pins versions but does not archive or hash PyPI wheels/source distributions;
restoration depends on their continued availability.

The benchmark imports the three ABIDES packages directly from this checkout.
They must not be fetched from PyPI as `abides-*=0.0.0`. If you also need installed
editable packages for other entry points, run:

```bash
python -m pip install --no-deps --no-build-isolation -e ./ABIDES/abides-core -e ./ABIDES/abides-markets -e ./ABIDES/abides-gym

# The starter's pyproject.toml needs a newer build backend temporarily.
python -m pip install --no-deps "setuptools==75.3.0"
python -m pip install --no-deps --no-build-isolation -e ./abides-ln-starter
python -m pip install --no-deps "setuptools==57.5.0"
```

The Conda file already selects the CUDA-enabled PyTorch build. On a machine with
an NVIDIA GPU and compatible driver, also run:

```bash
python ABIDES/check_execution_device.py --device cuda
```

The GPU driver and OS are outside this snapshot. macOS, native Windows and ARM
need a separate environment recipe. Avoid subsequently running `ABIDES/install.sh`
or installing another requirements file into this environment: those files have
different version pins.

## Known differences and checks

The Conda export was captured with
`conda list --name abides --explicit --no-pip --sha256`. The pip layer contains
distributions that Conda does not supply, plus the three pip-installed build-tool
overrides (`pip`, `setuptools`, `wheel`). Conda ownership was checked using its
package file manifests. Versions in `requirements-observed.txt` come from
`python -m pip list --format=json`, avoiding machine-specific `file://` paths
emitted by `pip freeze`.

Several distributions have duplicate metadata. In particular:

| Library | pip-reported version | Imported/source-verified version retained by the recipe |
| --- | --- | --- |
| NumPy | 1.22.0 | 1.24.4 |
| Pillow | 7.2.0 | 9.4.0 |
| zipp | 3.20.2 | 3.21.0 (Conda; declares Python >=3.9) |

`charset-normalizer` contains 3.4.0 Python sources mixed with 3.5.2 native
extensions and fails to import. A fresh restore uses the clean Conda 3.4.0
package, so it deliberately does not reproduce those broken files. All duplicate
metadata and additional import versions are recorded in `snapshot.json`.

The source environment's `pip check` fails with:

```text
torch 2.4.1 requires fsspec, which is not installed.
virtualenv 21.4.3 has requirement typing-extensions>=4.13.2; python_version < "3.11", but you have typing-extensions 4.12.2.
```

A clean restore can report additional conflicts once stale metadata is gone,
including Gym's Pillow constraint and the starter's NumPy constraint. These
conflicts were not repaired as part of capturing this snapshot.

The CPU actor/critic forward, backward and Adam-update check passed in the source
environment, as did the benchmark's `--help` command. CUDA execution, a fresh
installation and a full benchmark were not tested. Matching package versions
alone does not ensure identical benchmark results: share the same source,
checkpoints, seeds, inputs and device selection.
