import cupy as cp
import numpy as np
from cupy.cuda import runtime as r

print("CuPy:", cp.__version__)
print("NumPy:", np.__version__)
print("CUDA runtime:", r.runtimeGetVersion())
print("CUDA driver:", r.driverGetVersion())

n = r.getDeviceCount()
print("Devices:", n)
for i in range(n):
    p = r.getDeviceProperties(i)
    print(f"#{i}", p["name"].decode(), "CC", f"{p['major']}.{p['minor']}")