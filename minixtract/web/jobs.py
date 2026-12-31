"""Background jobs (download / train) with an in-memory + on-disk log and a progress fraction."""
from __future__ import annotations

import contextlib
import io
import threading
import time
import traceback
from collections import deque
from pathlib import Path


class Job:
    def __init__(self, kind: str, log_dir: Path):
        self.id = f"{int(time.time()*1000):x}-{kind}"
        self.kind = kind
        self.state = "running"          # running | stopping | stopped | done | failed
        self.stop = threading.Event()   # set by cancel(); long loops check it between steps
        self.progress = 0.0
        self.label = ""
        self.error: str | None = None
        self.started = time.time()
        self.finished: float | None = None
        self.lines: deque = deque(maxlen=400)
        self._lock = threading.Lock()
        self._file = None
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            self._file = open(log_dir / f"{self.id}.log", "a", encoding="utf-8")
        except OSError:
            self._file = None

    def log(self, msg=""):
        msg = str(msg).rstrip("\n")
        with self._lock:
            self.lines.append(msg)
            if self._file:
                self._file.write(msg + "\n")
                self._file.flush()

    def cancel(self):
        self.stop.set()
        if self.state == "running":
            self.state = "stopping"
            self.label = "stopping after the current step…"

    def set_progress(self, frac: float, label: str = ""):
        self.progress = max(0.0, min(1.0, frac))
        if label:
            self.label = label

    def finish(self, error: str | None = None, stopped: bool = False):
        self.state = "failed" if error else ("stopped" if stopped else "done")
        self.error = error
        self.finished = time.time()
        if self._file:
            self._file.close()

    def stdout(self):
        """A text stream that routes print() into the job log."""
        job = self

        class _W(io.TextIOBase):
            def write(self, s):
                if s and s.strip():
                    job.log(s)
                return len(s)

            def flush(self):
                pass

        return _W()

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "state": self.state, "progress": round(self.progress, 3),
                "cancellable": self.state == "running",
                "label": self.label, "error": self.error, "started": self.started, "finished": self.finished,
                "elapsed": round((self.finished or time.time()) - self.started, 1), "lines": list(self.lines)}


class JobManager:
    def __init__(self, log_dir="data/jobs"):
        self.log_dir = Path(log_dir)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._job: Job | None = None

    def running(self) -> bool:
        """True while a job's thread is alive (a 'stopping' job is still working and must block new jobs)."""
        return self._job is not None and self._job.state in ("running", "stopping")

    def cancel(self) -> bool:
        if self._job is not None and self._job.state == "running":
            self._job.cancel()
            return True
        return False

    def status(self) -> dict | None:
        j = self._job
        return j.to_dict() if j else None

    def start(self, kind: str, fn) -> dict:
        """Run fn(job) in a thread. Returns the job status; raises RuntimeError if a job is running."""
        with self._lock:
            if self.running():
                raise RuntimeError("a job is already running")
            job = Job(kind, self.log_dir)
            self._job = job

        def runner():
            try:
                fn(job)
            except Exception as e:  # noqa: BLE001
                job.log(traceback.format_exc())
                job.finish(f"{type(e).__name__}: {e}")
            else:
                job.set_progress(1.0, job.label or "done")     # keep a label the task set (e.g. "step complete")
                job.finish()

        self._thread = threading.Thread(target=runner, name=f"job-{kind}", daemon=True)
        self._thread.start()
        return job.to_dict()

    @contextlib.contextmanager
    def redirect(self, job: Job):
        import sys

        with contextlib.redirect_stdout(job.stdout()), contextlib.redirect_stderr(job.stdout()):
            yield sys
