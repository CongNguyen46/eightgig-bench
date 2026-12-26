"""Records GPU memory in the background."""

from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event, Thread
from typing import Protocol

SPILL_BYTES = 512 * 1024 * 1024
SHARED_COUNTER = r"\GPU Process Memory(*)\Shared Usage"
HEADER = "time_s,used_bytes,shared_bytes\n"


class GpuReader(Protocol):
    def used_bytes(self) -> int: ...
    def shared_bytes(self, pids: list[int]) -> int | None: ...
    def describe(self) -> dict: ...


class NvmlReader:
    """The first NVIDIA card. Raises pynvml.NVMLError when there is no working driver."""

    def __init__(self):
        import pynvml

        self._nvml = pynvml
        pynvml.nvmlInit()
        self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def used_bytes(self) -> int:
        return self._nvml.nvmlDeviceGetMemoryInfo(self._gpu).used

    def shared_bytes(self, pids: list[int]) -> int | None:
        values = read_counter(SHARED_COUNTER)
        if values is None:
            return None
        names = tuple(f"pid_{pid}_" for pid in pids)
        mine = [v for name, v in values.items() if name.startswith(names)]
        return sum(mine) if mine else None

    def describe(self) -> dict:
        return {
            "name": self._nvml.nvmlDeviceGetName(self._gpu),
            "total_bytes": self._nvml.nvmlDeviceGetMemoryInfo(self._gpu).total,
            "driver": self._nvml.nvmlSystemGetDriverVersion(),
        }


class ScriptedReader:
    """Plays back given readings, then repeats the last one. For tests and fake runs."""

    def __init__(self, used: list[int], shared: list[int | None]):
        self._used = list(used)
        self._shared = list(shared)
        self.driver = "fake"

    def used_bytes(self) -> int:
        return self._used.pop(0) if len(self._used) > 1 else self._used[0]

    def shared_bytes(self, pids: list[int]) -> int | None:
        return self._shared.pop(0) if len(self._shared) > 1 else self._shared[0]

    def describe(self) -> dict:
        return {"name": "Fake GPU", "total_bytes": 8 * 1024**3, "driver": self.driver}


class Monitor:
    def __init__(
        self,
        reader: GpuReader,
        pids: Callable[[], list[int]],
        csv_path: Path,
        interval_s: float = 0.25,
        shared_every_s: float = 5.0,
    ):
        self._reader = reader
        self._pids = pids
        self._path = csv_path
        self._interval = interval_s
        self._shared_every = shared_every_s
        self._done = Event()
        self._thread = Thread(target=self._loop, daemon=True)
        self.samples = 0
        self.errors = 0
        self.reset()

    def reset(self) -> None:
        self.peak_used = 0
        self.peak_shared: int | None = None

    def __enter__(self) -> Monitor:
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._done.set()
        self._thread.join()

    def _loop(self) -> None:
        next_shared = 0.0
        with self._path.open("a", encoding="utf-8", newline="\n") as f:
            if f.tell() == 0:
                f.write(HEADER)
            while not self._done.is_set():
                try:
                    used = self._reader.used_bytes()
                    shared = None
                    if time.monotonic() >= next_shared:
                        next_shared = time.monotonic() + self._shared_every
                        pids = self._pids()
                        shared = self._reader.shared_bytes(pids) if pids else None
                    self._record(f, used, shared)
                except Exception:  # noqa: BLE001  one bad reading must not end an overnight run
                    self.errors += 1
                self._done.wait(self._interval)

    def _record(self, f, used: int, shared: int | None) -> None:
        f.write(f"{time.time():.2f},{used},{'' if shared is None else shared}\n")
        f.flush()
        self.peak_used = max(self.peak_used, used)
        if shared is not None:
            self.peak_shared = max(self.peak_shared or 0, shared)
        self.samples += 1


class _Value(ctypes.Structure):
    _fields_ = [("status", ctypes.c_uint32), ("large", ctypes.c_int64)]


class _Item(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("value", _Value)]


def read_counter(path: str) -> dict[str, int] | None:
    """Current values of a Windows performance counter by instance name, or None if it cannot be read.

    Uses the English counter names, because Windows translates them on other-language systems.
    """
    if sys.platform != "win32":
        return None
    pdh = ctypes.WinDLL("pdh")
    handle = ctypes.c_void_p
    pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(handle)]
    pdh.PdhAddEnglishCounterW.argtypes = [handle, ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(handle)]
    pdh.PdhCollectQueryData.argtypes = [handle]
    pdh.PdhCloseQuery.argtypes = [handle]
    size, count = ctypes.c_uint32(0), ctypes.c_uint32(0)
    pdh.PdhGetFormattedCounterArrayW.argtypes = [
        handle, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
    ]  # fmt: skip
    large_format, more_data = 0x400, 0x800007D2

    query, counter = handle(), handle()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)):
        return None
    try:
        if pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter)) or pdh.PdhCollectQueryData(query):
            return None
        sizes = ctypes.byref(size), ctypes.byref(count)
        status = pdh.PdhGetFormattedCounterArrayW(counter, large_format, *sizes, None)
        if status & 0xFFFFFFFF != more_data:
            return None
        buffer = ctypes.create_string_buffer(size.value)
        if pdh.PdhGetFormattedCounterArrayW(counter, large_format, *sizes, buffer):
            return None
        items = ctypes.cast(buffer, ctypes.POINTER(_Item))
        # Several instances can share a name, so add them up. Status 0 and 1 mean a valid value.
        totals: dict[str, int] = {}
        for item in (items[i] for i in range(count.value)):
            if item.value.status in (0, 1):
                totals[item.name] = totals.get(item.name, 0) + item.value.large
        return totals
    finally:
        pdh.PdhCloseQuery(query)
