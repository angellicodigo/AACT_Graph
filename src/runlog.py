"""Run diagnostics (memory, timing, environment) for long graph builds.

Everything here is best-effort: a failure while measuring or logging is swallowed, so diagnostics can
never break, slow down noticeably, or kill the real job. Nothing is measured unless a RunLog is enabled.
"""

from __future__ import annotations

import gc
import itertools
import os
import platform
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional

from loguru import logger

MB = 1024 * 1024
_UNLIMITED = 1 << 60  # cgroup "no limit" values are huge


# --------------------------------------------------------------------------------------
# Memory measurement
# --------------------------------------------------------------------------------------
def _read_proc_kb(path: str, keys: tuple[str, ...]) -> dict[str, int]:
    out: dict[str, int] = {}
    with open(path, "r", encoding="ascii", errors="ignore") as f:
        for line in f:
            key, _, rest = line.partition(":")
            if key in keys:
                out[key] = int(rest.split()[0])
    return out


def _read_int(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="ascii") as f:
            text = f.read().strip()
        return None if text == "max" else int(text)
    except Exception:
        return None


def memory_snapshot() -> dict[str, Optional[float]]:
    """Process and machine memory in MB. Missing values are None. Never raises."""
    snap: dict[str, Optional[float]] = {
        "rss_mb": None, "peak_rss_mb": None, "vms_mb": None, "swap_mb": None, "threads": None,
        "sys_total_mb": None, "sys_avail_mb": None, "cgroup_used_mb": None, "cgroup_limit_mb": None,
    }
    try:
        status = _read_proc_kb("/proc/self/status", ("VmRSS", "VmHWM", "VmSize", "VmSwap"))
        snap["rss_mb"] = status.get("VmRSS", 0) / 1024 or None
        snap["peak_rss_mb"] = status.get("VmHWM", 0) / 1024 or None  # OS high-water mark for this process
        snap["vms_mb"] = status.get("VmSize", 0) / 1024 or None
        snap["swap_mb"] = status.get("VmSwap", 0) / 1024
    except Exception:
        pass

    try:
        import psutil

        proc = psutil.Process()
        if snap["rss_mb"] is None:
            snap["rss_mb"] = proc.memory_info().rss / MB
        snap["threads"] = proc.num_threads()
        vm = psutil.virtual_memory()
        snap["sys_total_mb"] = vm.total / MB
        snap["sys_avail_mb"] = vm.available / MB
    except Exception:
        try:
            info = _read_proc_kb("/proc/meminfo", ("MemTotal", "MemAvailable"))
            snap["sys_total_mb"] = info.get("MemTotal", 0) / 1024 or None
            snap["sys_avail_mb"] = info.get("MemAvailable", 0) / 1024 or None
        except Exception:
            pass

    if snap["peak_rss_mb"] is None:
        try:
            import resource

            snap["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB on Linux
        except Exception:
            pass

    # cgroup (v2, then v1): what a container / scheduler can actually enforce
    for used_p, limit_p in (
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
        ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        used, limit = _read_int(used_p), _read_int(limit_p)
        if used is not None:
            snap["cgroup_used_mb"] = used / MB
            if limit is not None and limit < _UNLIMITED:
                snap["cgroup_limit_mb"] = limit / MB
            break
    return snap


def format_snapshot(snap: Mapping[str, Optional[float]]) -> str:
    def f(key: str, label: str, digits: int = 0) -> str:
        v = snap.get(key)
        return f"{label}={v:,.{digits}f}MB" if v is not None else ""

    parts = [
        f("rss_mb", "rss"), f("peak_rss_mb", "peak"), f("vms_mb", "virt"),
        f("sys_avail_mb", "sys_avail"), f("cgroup_used_mb", "cgroup_used"), f("cgroup_limit_mb", "cgroup_limit"),
    ]
    if snap.get("swap_mb"):
        parts.append(f("swap_mb", "swap"))
    if snap.get("threads") is not None:
        parts.append(f"threads={int(snap['threads'])}")  # type: ignore[arg-type]
    return " ".join(p for p in parts if p)


def approx_collection_mb(coll: Any, sample: int = 20000) -> float:
    """Approximate size of a dict/set/list of small objects (strings). Samples large collections."""
    try:
        total = sys.getsizeof(coll)
        n = len(coll)
        if n == 0:
            return total / MB
        if isinstance(coll, Mapping):
            items: Iterable[Any] = itertools.islice(coll.items(), sample)
            per = sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in items)
        else:
            per = sum(sys.getsizeof(x) for x in itertools.islice(iter(coll), sample))
        counted = min(n, sample)
        return (total + per * (n / counted)) / MB
    except Exception:
        return 0.0


def file_size_mb(path: Path | str) -> Optional[float]:
    try:
        return Path(path).stat().st_size / MB
    except Exception:
        return None


def describe_graph(graph: Any) -> str:
    """Node and edge counts by type for a NetworkX graph."""
    try:
        from collections import Counter

        nodes = Counter(d.get("node_type", "?") for _, d in graph.nodes(data=True))
        edges = Counter(d.get("edge_type", "?") for _, _, d in graph.edges(data=True))
        return f"nodes by type={dict(nodes.most_common())} | edges by type={dict(edges.most_common())}"
    except Exception:
        return ""


class TimedIterator:
    """Wraps an iterator and accumulates the time spent waiting on it (e.g. parsing a big JSON file)."""

    def __init__(self, iterable: Iterable[Any]):
        self._it = iter(iterable)
        self.total_seconds = 0.0
        self.items = 0
        self._taken = 0.0

    def __iter__(self) -> "TimedIterator":
        return self

    def __next__(self) -> Any:
        start = time.perf_counter()
        try:
            return next(self._it)
        finally:
            self.total_seconds += time.perf_counter() - start
            self.items += 1

    def take_seconds(self) -> float:
        delta = self.total_seconds - self._taken
        self._taken = self.total_seconds
        return delta


# --------------------------------------------------------------------------------------
# RunLog: phases, heartbeat, peak attribution, optional tracemalloc
# --------------------------------------------------------------------------------------
class RunLog:
    """Phase timing + memory attribution + a background heartbeat. A disabled RunLog does nothing."""

    WARN_FRACTIONS = (0.70, 0.80, 0.90, 0.95)

    def __init__(
        self,
        enabled: bool = True,
        interval_s: float = 30.0,
        memory_limit_mb: Optional[float] = None,
        trace_memory: bool = False,
    ):
        self.enabled = enabled
        self.interval_s = max(1.0, float(interval_s))
        self.memory_limit_override_mb = memory_limit_mb
        self.trace_memory = trace_memory

        self.phase_name = "startup"
        self.phase_seconds: dict[str, float] = {}
        self.phase_calls: dict[str, int] = {}
        self.phase_rss_growth_mb: dict[str, float] = {}      # sum of positive RSS deltas
        self.phase_max_rss_mb: dict[str, float] = {}
        self.hwm_raised_in: list[tuple[str, float]] = []      # (phase, new OS high-water mark MB)
        self._last_hwm_mb = 0.0
        self.sampled_peak_rss_mb = 0.0
        self.sampled_peak_phase = ""
        self._warned: set[float] = set()
        self._started_at = time.perf_counter()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._prev_trace: Any = None
        self._started = False

    # ---- lifecycle ----------------------------------------------------------------
    def start(self, config: Optional[Mapping[str, Any]] = None, data_dir: Optional[Path] = None,
              extra_files: Optional[Mapping[str, Path]] = None) -> None:
        if not self.enabled or self._started:
            return
        self._started = True
        self._started_at = time.perf_counter()
        try:
            self._log_environment(config or {}, data_dir, extra_files or {})
        except Exception as exc:  # pragma: no cover - diagnostics must never raise
            logger.debug(f"environment logging failed: {exc!r}")
        if self.trace_memory:
            try:
                import tracemalloc

                tracemalloc.start(10)
                logger.info("tracemalloc ENABLED (opt-in; slows the run and only sees Python-level allocations, "
                            "not Arrow/pandas C buffers)")
            except Exception as exc:
                logger.warning(f"could not start tracemalloc: {exc!r}")
        self._last_hwm_mb = float(self._snap().get("peak_rss_mb") or 0.0)
        self._thread = threading.Thread(target=self._heartbeat, name="runlog-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.enabled or not self._started:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            self._log_summary()
        except Exception as exc:  # pragma: no cover
            logger.debug(f"summary logging failed: {exc!r}")
        if self.trace_memory:
            try:
                import tracemalloc

                tracemalloc.stop()
            except Exception:
                pass
        self._started = False

    def log_failure(self, exc: BaseException) -> None:
        if not self.enabled:
            return
        try:
            snap = self._snap()
            logger.error(
                f"RUN FAILED in phase '{self.phase_name}' after {self._elapsed():,.0f}s: {exc!r} | {format_snapshot(snap)}"
            )
            logger.error("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
        except Exception:  # pragma: no cover
            pass

    # ---- measurement --------------------------------------------------------------
    @staticmethod
    def _snap() -> dict[str, Optional[float]]:
        try:
            return memory_snapshot()
        except Exception:
            return {}

    def _elapsed(self) -> float:
        return time.perf_counter() - self._started_at

    def limit_mb(self, snap: Optional[Mapping[str, Optional[float]]] = None) -> Optional[float]:
        if self.memory_limit_override_mb:
            return self.memory_limit_override_mb
        snap = snap or self._snap()
        limits = [v for v in (snap.get("cgroup_limit_mb"), snap.get("sys_total_mb")) if v]
        return min(limits) if limits else None

    def sample(self) -> dict[str, Optional[float]]:
        """Takes a snapshot; updates sampled peak and emits one-time threshold warnings."""
        snap = self._snap()
        rss = snap.get("rss_mb")
        if rss:
            if rss > self.sampled_peak_rss_mb:
                self.sampled_peak_rss_mb = rss
                self.sampled_peak_phase = self.phase_name
            limit = self.limit_mb(snap)
            if limit:
                frac = rss / limit
                crossed = [t for t in self.WARN_FRACTIONS if frac >= t and t not in self._warned]
                if crossed:
                    self._warned.update(t for t in self.WARN_FRACTIONS if t <= max(crossed))  # warn once, not per level
                    logger.warning(
                        f"MEMORY {frac:.0%} of limit ({rss:,.0f} / {limit:,.0f} MB) in phase "
                        f"'{self.phase_name}' | {format_snapshot(snap)}"
                    )
        return snap

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                snap = self.sample()
                logger.info(
                    f"HEARTBEAT phase='{self.phase_name}' elapsed={self._elapsed():,.0f}s | {format_snapshot(snap)}"
                )
            except Exception:
                pass

    @contextmanager
    def phase(self, name: str) -> Iterator[dict[str, float]]:
        """Times a block and records the memory change. Yields a dict filled in on exit
        ("seconds", "rss_delta_mb", "rss_after_mb")."""
        info: dict[str, float] = {"seconds": 0.0, "rss_delta_mb": 0.0, "rss_after_mb": 0.0}
        if not self.enabled:
            yield info
            return

        before = self._snap()
        previous = self.phase_name
        self.phase_name = name
        start = time.perf_counter()
        logger.debug(f"PHASE START '{name}' | {format_snapshot(before)}")
        try:
            yield info
        finally:
            seconds = time.perf_counter() - start
            try:
                after = self.sample()
                rss_before, rss_after = before.get("rss_mb") or 0.0, after.get("rss_mb") or 0.0
                delta = rss_after - rss_before
                info.update({"seconds": seconds, "rss_delta_mb": delta, "rss_after_mb": rss_after})

                self.phase_seconds[name] = self.phase_seconds.get(name, 0.0) + seconds
                self.phase_calls[name] = self.phase_calls.get(name, 0) + 1
                self.phase_rss_growth_mb[name] = self.phase_rss_growth_mb.get(name, 0.0) + max(delta, 0.0)
                self.phase_max_rss_mb[name] = max(self.phase_max_rss_mb.get(name, 0.0), rss_after)

                hwm = after.get("peak_rss_mb") or 0.0
                if hwm > self._last_hwm_mb + 1.0:
                    self.hwm_raised_in.append((name, hwm))
                    self._last_hwm_mb = hwm
                    logger.info(f"NEW PEAK RSS {hwm:,.0f} MB reached during phase '{name}'")
                logger.debug(
                    f"PHASE END   '{name}' {seconds:.2f}s rss {rss_before:,.0f} -> {rss_after:,.0f} MB "
                    f"({delta:+,.0f}) | {format_snapshot(after)}"
                )
            except Exception:  # pragma: no cover
                pass
            self.phase_name = previous

    # ---- optional tracemalloc -----------------------------------------------------
    def trace_top(self, label: str, top_n: int = 8) -> None:
        """Logs the top Python allocation sites and the biggest growth since the last call."""
        if not (self.enabled and self.trace_memory):
            return
        try:
            import tracemalloc

            if not tracemalloc.is_tracing():
                return
            snapshot = tracemalloc.take_snapshot().filter_traces(
                (tracemalloc.Filter(False, tracemalloc.__file__), tracemalloc.Filter(False, "<frozen importlib._bootstrap>"))
            )
            cur, peak = tracemalloc.get_traced_memory()
            logger.info(f"TRACEMALLOC [{label}] python-allocated={cur / MB:,.0f}MB peak={peak / MB:,.0f}MB")
            for stat in snapshot.statistics("lineno")[:top_n]:
                logger.info(f"TRACEMALLOC top   {stat.size / MB:>9,.1f}MB {stat.count:>10,} blocks  {stat.traceback[0]}")
            if self._prev_trace is not None:
                for stat in snapshot.compare_to(self._prev_trace, "lineno")[:top_n]:
                    if stat.size_diff > 0:
                        logger.info(f"TRACEMALLOC grew  {stat.size_diff / MB:>+9,.1f}MB  {stat.traceback[0]}")
            self._prev_trace = snapshot
        except Exception as exc:
            logger.debug(f"trace_top failed: {exc!r}")

    # ---- reports ------------------------------------------------------------------
    def _log_environment(self, config: Mapping[str, Any], data_dir: Optional[Path],
                         extra_files: Mapping[str, Path]) -> None:
        snap = self._snap()
        logger.info("=" * 100)
        logger.info(f"RUN START | python {platform.python_version()} on {platform.platform()} | pid={os.getpid()} "
                    f"| cpus={os.cpu_count()}")
        versions = []
        for mod in ("pandas", "pyarrow", "networkx", "numpy", "ijson", "psutil", "loguru"):
            try:
                versions.append(f"{mod}={__import__(mod).__version__}")
            except Exception:
                versions.append(f"{mod}=NOT INSTALLED")
        logger.info("libraries: " + " ".join(versions))
        logger.info(f"config: {dict(config)}")
        logger.info(f"memory at start: {format_snapshot(snap)}")
        limit = self.limit_mb(snap)
        source = ("--memory_limit_gb" if self.memory_limit_override_mb else
                  "cgroup limit" if snap.get("cgroup_limit_mb") else "machine total")
        logger.info(f"memory limit used for warnings: {limit:,.0f} MB ({source}); warns at "
                    f"{', '.join(f'{t:.0%}' for t in self.WARN_FRACTIONS)}" if limit else "memory limit unknown")
        lsf = {k: v for k, v in os.environ.items() if k.startswith("LSB_") and k in (
            "LSB_JOBID", "LSB_JOBNAME", "LSB_QUEUE", "LSB_HOSTS", "LSB_MCPU_HOSTS", "LSB_DJOB_NUMPROC")}
        if lsf:
            logger.info(f"LSF job env: {lsf}")
        for label, path in extra_files.items():
            size = file_size_mb(path)
            logger.info(f"{label}: {path} ({size:,.1f} MB)" if size is not None else f"{label}: {path} (missing)")
        if data_dir is not None and Path(data_dir).is_dir():
            files = sorted(Path(data_dir).glob("*.txt"), key=lambda p: p.stat().st_size, reverse=True)[:12]
            logger.info("AACT files (largest first): " + ", ".join(f"{p.name}={p.stat().st_size / MB:,.0f}MB" for p in files))
        logger.info("=" * 100)

    def _log_summary(self) -> None:
        snap = self._snap()
        logger.info("=" * 100)
        logger.info(f"RUN SUMMARY | wall time {self._elapsed():,.0f}s | final {format_snapshot(snap)}")
        logger.info(f"sampled peak RSS {self.sampled_peak_rss_mb:,.0f} MB during phase '{self.sampled_peak_phase}'; "
                    f"OS high-water mark {snap.get('peak_rss_mb') or 0:,.0f} MB")
        if self.hwm_raised_in:
            logger.info("peak RSS was raised in: " + " -> ".join(f"{n} ({v:,.0f}MB)" for n, v in self.hwm_raised_in[-8:]))
        logger.info(f"{'phase':<34}{'calls':>7}{'total s':>10}{'avg s':>9}{'rss growth MB':>15}{'max rss MB':>12}")
        for name, secs in sorted(self.phase_seconds.items(), key=lambda kv: kv[1], reverse=True):
            calls = self.phase_calls[name]
            logger.info(f"{name:<34}{calls:>7}{secs:>10,.1f}{secs / calls:>9,.2f}"
                        f"{self.phase_rss_growth_mb.get(name, 0):>15,.0f}{self.phase_max_rss_mb.get(name, 0):>12,.0f}")
        logger.info("=" * 100)


def collect_garbage(runlog: RunLog, label: str = "gc.collect") -> None:
    """gc.collect() with the freed-memory delta logged."""
    with runlog.phase(label) as info:
        collected = gc.collect()
    if runlog.enabled:
        logger.debug(f"gc: collected {collected:,} objects, rss {info['rss_delta_mb']:+,.0f} MB")
