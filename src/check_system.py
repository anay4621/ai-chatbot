import shutil
import torch


def ram_gb():
    with open("/proc/meminfo") as f:
        info = {line.split(":")[0]: int(line.split()[1]) for line in f}
    total = info["MemTotal"] / 1024 / 1024
    free = info["MemAvailable"] / 1024 / 1024
    return total, free


total, free = ram_gb()
disk = shutil.disk_usage("/home")

print(f"RAM total:     {total:.1f} GB")
print(f"RAM available: {free:.1f} GB")
print(f"Disk free:     {disk.free / 1024**3:.1f} GB")
print(f"CUDA GPU:      {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU name:      {torch.cuda.get_device_name(0)}")