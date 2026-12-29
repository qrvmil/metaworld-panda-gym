"""Optional on-board NVML energy counter. None means unsupported, never a zero-cost estimate."""

import ctypes
import os


class Energy:
    def __init__(self):
        self.handle = ctypes.c_void_p()
        self.api = None
        if os.environ.get("SLURM_JOB_ID"):
            return
        try:
            api = ctypes.CDLL("libnvidia-ml.so.1")
            if api.nvmlInit_v2() != 0:
                return
            if api.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)) != 0:
                return
            self.api = api
            self.read()
        except (OSError, AttributeError):
            self.api = None

    def read(self):
        if self.api is None:
            return None
        value = ctypes.c_ulonglong()
        if self.api.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(value)) != 0:
            return None
        return value.value / 1000


def difference(start, end):
    return round(end - start, 4) if start is not None and end is not None and end > start else None


if __name__ == "__main__":
    meter = Energy()
    print("NVML joules", meter.read())
