"""Check that ModelLab's PyTorch install can execute CUDA operations."""

import sys

import torch


def main():
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    available = torch.cuda.is_available()
    print(f"CUDA available: {available}")
    if not available:
        raise SystemExit("CUDA is unavailable in this environment.")

    # Detection alone does not prove the build can execute on this GPU.
    device = torch.device("cuda:0")
    values = torch.tensor([1, 2, 3], device=device)
    result = (values * 2).tolist()
    free, total = torch.cuda.mem_get_info(device)
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Compute capability: {torch.cuda.get_device_capability(device)}")
    print(f"VRAM: {free / 1024**3:.2f} GiB free of {total / 1024**3:.2f} GiB")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    print(f"CUDA calculation: {result}")


if __name__ == "__main__":
    main()
