import torch

# Display the installed PyTorch version.
print("PyTorch version:", torch.__version__)

# Check whether PyTorch can access the NVIDIA GPU.
print("CUDA available:", torch.cuda.is_available())

# CUDA is NVIDIA's computing platform.
# We will use it to run model inference on the GPU.
if torch.cuda.is_available():

    print("CUDA version:", torch.version.cuda)

    # Display the name of the detected GPU.
    print("GPU:", torch.cuda.get_device_name(0))

    # Retrieve GPU hardware information.
    properties = torch.cuda.get_device_properties(0)

    # Convert bytes into GiB.
    vram = properties.total_memory / (1024 ** 3)

    print(f"Total VRAM: {vram:.2f} GiB")

    # Actually execute a tensor operation on the GPU.
    # This verifies more than just GPU detection.
    x = torch.tensor([1.0, 2.0, 3.0], device="cuda")

    print("GPU calculation:", x * 2)

else:
    print("GPU unavailable. Check your PyTorch installation.")