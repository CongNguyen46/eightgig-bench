import sys
import time

import pytest

from eightgig_bench.monitor import SPILL_BYTES, Monitor, ScriptedReader, read_counter

GIB = 1024**3


def run(reader, path, until):
    with Monitor(reader, lambda: [1], path, interval_s=0.01, shared_every_s=0.01) as monitor:
        deadline = time.monotonic() + 5
        while not until(monitor) and time.monotonic() < deadline:
            time.sleep(0.01)
    return monitor


def test_peak_and_csv(tmp_path):
    path = tmp_path / "memory.csv"
    monitor = run(ScriptedReader([GIB, 5 * GIB, 3 * GIB], [0, 7, 2]), path, lambda m: m.samples >= 4)
    assert monitor.peak_used == 5 * GIB
    assert monitor.peak_shared == 7
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "time_s,used_bytes,shared_bytes"
    assert lines[1].endswith(f",{GIB},0")
    assert len(lines) == monitor.samples + 1


def test_unavailable_counter_is_none_not_zero(tmp_path):
    path = tmp_path / "memory.csv"
    monitor = run(ScriptedReader([GIB], [None]), path, lambda m: m.samples >= 3)
    assert monitor.peak_shared is None
    assert path.read_text(encoding="utf-8").splitlines()[1].endswith(f",{GIB},")


def test_reader_error_does_not_stop_the_run(tmp_path):
    class Flaky(ScriptedReader):
        calls = 0

        def used_bytes(self):
            self.calls += 1
            if self.calls % 2:
                raise RuntimeError("driver busy")
            return super().used_bytes()

    monitor = run(Flaky([GIB], [0]), tmp_path / "m.csv", lambda m: m.samples >= 3)
    assert monitor.errors >= 3
    assert monitor.peak_used == GIB


def test_monitor_appends_when_resumed(tmp_path):
    path = tmp_path / "memory.csv"
    run(ScriptedReader([GIB], [0]), path, lambda m: m.samples >= 2)
    before = path.read_text(encoding="utf-8")
    run(ScriptedReader([2 * GIB], [0]), path, lambda m: m.samples >= 2)
    after = path.read_text(encoding="utf-8")
    assert after.startswith(before)
    assert after.count("time_s") == 1


def test_reset_forgets_an_earlier_peak(tmp_path):
    reader = ScriptedReader([5 * GIB, GIB], [9, 1])
    with Monitor(reader, lambda: [1], tmp_path / "m.csv", interval_s=0.01, shared_every_s=0.01) as monitor:
        while monitor.samples < 3:
            time.sleep(0.01)
        monitor.reset()
        start = monitor.samples
        while monitor.samples < start + 2:
            time.sleep(0.01)
    assert (monitor.peak_used, monitor.peak_shared) == (GIB, 1)


def test_nothing_running_reads_no_shared_memory(tmp_path):
    with Monitor(ScriptedReader([GIB], [5]), list, tmp_path / "m.csv", interval_s=0.01) as monitor:
        while monitor.samples < 2:
            time.sleep(0.01)
    assert monitor.peak_shared is None


def test_spill_threshold():
    assert SPILL_BYTES == 536_870_912


@pytest.mark.skipif(sys.platform != "win32", reason="Windows performance counters")
def test_windows_counter_reads_real_values():
    values = read_counter(r"\Process(*)\Working Set")
    assert values and max(values.values()) > 1_000_000


@pytest.mark.skipif(sys.platform != "win32", reason="Windows performance counters")
def test_unknown_windows_counter_is_none():
    assert read_counter(r"\No Such Object(*)\No Such Counter") is None


@pytest.mark.skipif(sys.platform == "win32", reason="other systems")
def test_counter_is_none_elsewhere():
    assert read_counter(r"\Process(*)\Working Set") is None
