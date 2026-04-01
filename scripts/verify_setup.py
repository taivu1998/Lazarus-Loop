#!/usr/bin/env python3
"""
Setup Verification Script for Lazarus Loop.

Run this script to check if all dependencies are installed correctly
and your environment is ready for training.

Usage:
    python scripts/verify_setup.py
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.getcwd())


def check_import(module_name: str, package_name: str = None) -> tuple:
    """Check if a module can be imported."""
    if package_name is None:
        package_name = module_name
    try:
        module = __import__(module_name)
        version = getattr(module, '__version__', 'unknown')
        return True, version
    except ImportError as e:
        return False, str(e)


def check_cuda() -> dict:
    """Check CUDA availability and configuration."""
    result = {
        "available": False,
        "version": None,
        "device_count": 0,
        "device_name": None,
        "bf16_support": False,
    }

    try:
        import torch
        result["available"] = torch.cuda.is_available()
        if result["available"]:
            result["version"] = torch.version.cuda
            result["device_count"] = torch.cuda.device_count()
            result["device_name"] = torch.cuda.get_device_name(0)
            result["bf16_support"] = torch.cuda.is_bf16_supported()
    except Exception as e:
        result["error"] = str(e)

    return result


def check_openai_api() -> tuple:
    """Check if OpenAI API key is set."""
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        # Mask the key for display
        masked = api_key[:8] + "..." + api_key[-4:] if len(api_key) > 12 else "***"
        return True, masked
    return False, "Not set"


def check_wandb() -> tuple:
    """Check if Weights & Biases is configured."""
    try:
        import wandb
        if wandb.api.api_key:
            return True, "Configured"
        return False, "API key not set (run: wandb login)"
    except Exception as e:
        return False, str(e)


def check_project_modules() -> dict:
    """Check if project modules can be imported."""
    results = {}
    modules = [
        "src.utils",
        "src.config_parser",
        "src.model",
        "src.dataset",
        "src.collator",
    ]

    for module in modules:
        try:
            __import__(module)
            results[module] = (True, "OK")
        except ImportError as e:
            results[module] = (False, str(e))

    return results


def check_config() -> tuple:
    """Check if config file exists and is valid."""
    config_path = "configs/config.yaml"
    if not os.path.exists(config_path):
        return False, "Config file not found"

    try:
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Check required keys
        required = ['project', 'model', 'training', 'data']
        missing = [k for k in required if k not in config]
        if missing:
            return False, f"Missing keys: {missing}"

        return True, "Valid"
    except Exception as e:
        return False, str(e)


def print_status(name: str, status: bool, detail: str = "", indent: int = 0):
    """Print a status line with color coding."""
    prefix = "  " * indent
    icon = "OK" if status else "FAIL"
    color = "\033[92m" if status else "\033[91m"
    reset = "\033[0m"

    if detail:
        print(f"{prefix}[{color}{icon}{reset}] {name}: {detail}")
    else:
        print(f"{prefix}[{color}{icon}{reset}] {name}")


def main():
    print("=" * 60)
    print("Lazarus Loop - Setup Verification")
    print("=" * 60)
    print()

    all_ok = True

    # 1. Core Dependencies
    print("1. Core Dependencies:")
    core_deps = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("trl", "trl"),
        ("peft", "peft"),
    ]

    for module, package in core_deps:
        ok, version = check_import(module, package)
        print_status(module, ok, version, indent=1)
        if not ok:
            all_ok = False

    print()

    # 2. Optional Dependencies
    print("2. Optional Dependencies:")
    optional_deps = [
        ("unsloth", "unsloth"),
        ("vllm", "vllm"),
        ("bitsandbytes", "bitsandbytes"),
    ]

    for module, package in optional_deps:
        ok, version = check_import(module, package)
        print_status(module, ok, version, indent=1)
        # Optional deps don't fail the check

    print()

    # 3. CUDA Status
    print("3. GPU/CUDA Status:")
    cuda = check_cuda()
    print_status("CUDA Available", cuda["available"], indent=1)
    if cuda["available"]:
        print_status("CUDA Version", True, cuda["version"], indent=1)
        print_status("Device", True, cuda["device_name"], indent=1)
        print_status("BF16 Support", cuda["bf16_support"], indent=1)
    else:
        print("   (GPU training will not be available)")
        print("   For CPU-only: Training will be slow but possible")

    print()

    # 4. API Keys
    print("4. API Configuration:")
    openai_ok, openai_detail = check_openai_api()
    print_status("OpenAI API Key", openai_ok, openai_detail, indent=1)
    if not openai_ok:
        print("   (Required for data generation - set OPENAI_API_KEY)")

    wandb_ok, wandb_detail = check_wandb()
    print_status("Weights & Biases", wandb_ok, wandb_detail, indent=1)
    if not wandb_ok:
        print("   (Optional - run 'wandb login' or set WANDB_API_KEY)")

    print()

    # 5. Project Modules
    print("5. Project Modules:")
    project_modules = check_project_modules()
    for module, (ok, detail) in project_modules.items():
        print_status(module, ok, detail if not ok else "", indent=1)
        if not ok:
            all_ok = False

    print()

    # 6. Configuration
    print("6. Configuration:")
    config_ok, config_detail = check_config()
    print_status("configs/config.yaml", config_ok, config_detail, indent=1)
    if not config_ok:
        all_ok = False

    print()

    # 7. TRL API Version Check
    print("7. TRL API Version:")
    try:
        from trl import SFTConfig
        print_status("SFTConfig available", True, "Modern TRL API", indent=1)
    except ImportError:
        print_status("SFTConfig available", False, "Using legacy API", indent=1)
        print("   (Consider upgrading TRL: pip install --upgrade trl)")

    print()
    print("=" * 60)

    if all_ok:
        print("\033[92mAll required checks passed!\033[0m")
        print()
        print("Next steps:")
        print("  1. Set OPENAI_API_KEY if not already set")
        print("  2. Run 'make data' to generate training data")
        print("  3. Run 'make train' to start training")
        print("  4. Run 'make evaluate' to evaluate the model")
    else:
        print("\033[91mSome checks failed. Please fix the issues above.\033[0m")
        print()
        print("Common fixes:")
        print("  - pip install -r requirements.txt")
        print("  - pip install unsloth")
        print("  - export OPENAI_API_KEY='sk-...'")

    print("=" * 60)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
