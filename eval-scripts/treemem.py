"""Memory of a whole process tree on macOS: the summed physical footprint (what Activity Monitor and top call Memory)
of a process and all its children, sampled while it runs. /usr/bin/time -l reports only the top process, so it missed
Bodhan, SraVaani and the second engines, which mixscribe runs as child processes (found 21 Dec 2026)."""
import ctypes
import subprocess
import threading

_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
_RUSAGE_INFO_V0 = 0
_FOOTPRINT = 7  # rusage_info_v0 after its 16-byte uuid: user, system, pkg_idle_wkups, interrupt_wkups, pageins, wired, resident, phys_footprint


def footprint(pid: int) -> int:
    """Bytes of physical footprint of one process, 0 if it is gone."""
    info = (ctypes.c_uint64 * 64)()
    if _libproc.proc_pid_rusage(pid, _RUSAGE_INFO_V0, ctypes.byref(info)):
        return 0
    return info[2 + _FOOTPRINT]  # two uint64 slots hold the uuid


def children(pid: int) -> list[int]:
    pids = (ctypes.c_int * 4096)()
    count = _libproc.proc_listchildpids(pid, pids, ctypes.sizeof(pids))
    return [pids[i] for i in range(max(count, 0)) if pids[i] > 0]


def tree(pid: int) -> list[int]:
    found, todo = [], [pid]
    while todo:
        p = todo.pop()
        found.append(p)
        todo += children(p)
    return found


def command(pid: int) -> str:
    done = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    return " ".join(done.stdout.split())[:160]


class Peak:
    """Samples the tree under `pid` every `every` seconds until stopped; `.peak` is the largest summed footprint seen,
    in bytes, `.parts` the processes' footprints at that moment and `.most` each process's own largest footprint
    (command line -> bytes), which shows what a later phase would reach once the peak's holder is fixed. Use as a
    context manager around the run."""

    def __init__(self, pid: int, every: float = 0.25):
        self.pid, self.every, self.peak, self.parts, self.most, self._names = pid, every, 0, {}, {}, {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop.is_set():
            now = {p: footprint(p) for p in tree(self.pid)}
            for p, b in now.items():
                if b > self.most.get(self._name(p), 0):
                    self.most[self._name(p)] = b
            if sum(now.values()) > self.peak:
                self.peak = sum(now.values())
                self.parts = {self._name(p): b for p, b in now.items() if b}
            self._stop.wait(self.every)

    def _name(self, pid: int) -> str:
        if pid not in self._names:
            self._names[pid] = f"{pid} {command(pid)}"
        return self._names[pid]

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()


if __name__ == "__main__":  # self-check: a child holding 600 MB shows up in the tree's peak
    import os
    import sys
    assert footprint(os.getpid()) > 1e6 and footprint(999999) == 0
    hold = "import time; b = bytearray(600_000_000); b[::4096] = b'x' * len(b[::4096]); time.sleep(3)"
    shell = subprocess.Popen(["/bin/sh", "-c", f"{sys.executable} -c \"{hold}\""])
    with Peak(shell.pid, 0.2) as meter:
        shell.wait()
    assert meter.peak > 550e6, meter.peak
    assert any("bytearray" in name and b > 550e6 for name, b in meter.parts.items()), meter.parts
    assert any("bytearray" in name and b > 550e6 for name, b in meter.most.items()), meter.most
    print(f"ok: child tree peak {meter.peak / 1e9:.2f} GB")
