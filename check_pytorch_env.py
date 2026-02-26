import torch
import sys
import platform

def check_pytorch_environment():
    print("="*40)
    print("PyTorch Environment Check")
    print("="*40)

    # 1. Check Python Version
    print(f"Python Version: {sys.version.split()[0]}")
    print(f"OS: {platform.system()} {platform.release()}")

    # 2. Check PyTorch Version
    try:
        print(f"PyTorch Version: {torch.__version__}")
    except NameError:
        print("Error: PyTorch is not installed.")
        return

    # 3. Check Device Availability
    print("-" * 20)
    print("Device Availability:")
    
    # CUDA (NVIDIA GPUs)
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    if cuda_available:
        print(f"CUDA Device Count: {torch.cuda.device_count()}")
        print(f"Current CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")

    # MPS (Apple Silicon GPUs)
    mps_available = torch.backends.mps.is_available()
    print(f"MPS (Apple Metal) Available: {mps_available}")
    if mps_available:
        print("MPS is built correctly and available.")

    # CPU
    print(f"CPU Threads: {torch.get_num_threads()}")

    # 4. Select Best Available Device
    device = torch.device("cpu")
    if cuda_available:
        device = torch.device("cuda")
    elif mps_available:
        device = torch.device("mps")
    
    print("-" * 20)
    print(f"Selected Device: {device}")

    # 5. Simple Tensor Operation Test
    print("-" * 20)
    print("Running simple tensor test...")
    try:
        x = torch.rand(5, 3).to(device)
        y = torch.rand(5, 3).to(device)
        z = x + y
        print(f"Success! Tensor operation completed on {device}.")
        print(f"Sample result:\n{z}")
    except Exception as e:
        print(f"Error during tensor operation: {e}")

if __name__ == "__main__":
    check_pytorch_environment()