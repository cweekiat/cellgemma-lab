#!/usr/bin/env python3
"""Can this machine run CellGemma? Honest answer, with the numbers.

Run:  python scripts/check_env.py
"""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path

# CellGemma's three weight files, from the Hugging Face repository.
WEIGHTS_BYTES = 4_953_075_430 + 6_069_289_112 + 4_438_775_486
EXTRAS_BYTES = 65_185_883 + 30_786_275 + 40_629_537  # controls, gene sentences, tokenizer
GOOGLE_STATED_VRAM_GB = 18.0

REQUIRED = ["numpy", "torch"]
FOR_REAL_MODEL = ["transformers", "huggingface_hub", "safetensors", "accelerate"]


def total_ram_gb() -> float | None:
    try:
        if platform.system() == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True
            )
            return int(out.stdout.strip()) / 1e9
        if platform.system() == "Linux":
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except Exception:  # noqa: BLE001
        return None
    return None


def gpu_info() -> tuple[str, float | None]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return f"CUDA: {props.name}", props.total_memory / 1e9
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "Apple MPS (shares system memory)", None
    except Exception:  # noqa: BLE001
        pass
    return "none detected", None


def main() -> int:
    print("=" * 70)
    print("CellGemma environment check")
    print("=" * 70)

    print(f"\nMachine:  {platform.system()} {platform.machine()}")
    print(f"Python:   {platform.python_version()}  ({sys.executable})")

    ram = total_ram_gb()
    print(f"Memory:   {ram:.1f} GB" if ram else "Memory:   unknown")

    accel, vram = gpu_info()
    print(f"Accel:    {accel}" + (f", {vram:.1f} GB dedicated" if vram else ""))

    free = shutil.disk_usage(Path.home()).free / 1e9
    need_disk = (WEIGHTS_BYTES + EXTRAS_BYTES) / 1e9
    print(f"Disk free: {free:.1f} GB (download needs {need_disk:.1f} GB)")

    print("\nPackages:")
    missing_core, missing_model = [], []
    for group, names, bucket in (
        ("required", REQUIRED, missing_core),
        ("for the real model", FOR_REAL_MODEL, missing_model),
    ):
        for name in names:
            try:
                mod = importlib.import_module(name)
                print(f"  [ok]      {name} {getattr(mod, '__version__', '')}")
            except Exception:  # noqa: BLE001
                print(f"  [MISSING] {name}  ({group})")
                bucket.append(name)

    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    print(f"\nWeights in full precision: {WEIGHTS_BYTES / 1e9:.1f} GB")
    print(f"Google's stated requirement: about {GOOGLE_STATED_VRAM_GB:.0f} GB of GPU memory")

    usable = (vram if vram else (ram * 0.75 if ram else 0.0))
    label = "dedicated GPU memory" if vram else "system memory (75% of total, leaving room for the OS)"
    print(f"Usable here: about {usable:.1f} GB of {label}")

    if usable >= GOOGLE_STATED_VRAM_GB:
        print("\n-> Full precision should fit. Run scripts/phase0_calibration.py here.")
        verdict = 0
    elif usable >= 6.0:
        print("\n-> Full precision will NOT fit on this machine.")
        print("   4-bit would fit numerically, but Google documents 4-bit for demos")
        print("   only and has not benchmarked its accuracy. For a model whose")
        print("   published correlations are 0.15-0.6, do not publish 4-bit numbers.")
        print("\n   Recommended: run generation on Colab (A100/L4) or another cloud GPU.")
        print("   Everything else in this project - preprocessing, prompt building,")
        print("   scoring, decoder retraining - runs fine here.")
        print("\n   Right now, do this:  python scripts/dry_run.py")
        verdict = 1
    else:
        print("\n-> This machine cannot run the model in any configuration.")
        verdict = 1

    if free < need_disk + 10:
        print(f"\nWARNING: only {free:.1f} GB free. Downloading the weights would leave")
        print(f"         about {free - need_disk:.1f} GB. Free up space or use cloud.")

    if missing_core:
        print(f"\nInstall to run the dry run:   pip install {' '.join(missing_core)}")
    if missing_model:
        print(f"Install to run the real model: pip install {' '.join(missing_model)}")

    return verdict


if __name__ == "__main__":
    raise SystemExit(main())
