"""Request capture (config "capture"): each finished request's prompt and output token ids, with the figures the server
already keeps for it (finish, prompt and decode times, reused tokens, drafts offered and accepted), as JSON lines, for
offline work on this deployment's own traffic: drafter training and replay, routing studies.  Off unless the config
names a directory.

The request path only enqueues references (`record`: never blocks, never raises).  A writer thread serializes them to
`capture-<UTC start>.jsonl`, starts a new file each UTC hour, compresses each finished file with zstd (long-distance
matching: a conversation resends its whole history every turn, so an hour of an agent session compresses to little
more than its new tokens) and deletes the oldest compressed files past the byte cap.  A full queue drops the record
(counted in `dropped`); a failing writer drops records, says so once, and keeps trying.  Files are the owner's only
(0700 directory, 0600 files): prompts carry whatever the client sent.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path

try:
    from compression import zstd            # Python 3.14
except ImportError:                         # pragma: no cover - older Pythons cannot capture
    zstd = None

_STOP = object()
CHUNK = 1 << 20                             # compression reads a finished file this much at a time


def _hour(t: float) -> str:
    return time.strftime("%Y%m%dT%H", time.gmtime(t))


class RequestCapture:
    QUEUE_MAX = 256                          # records waiting for the writer; more are dropped, not waited for

    def __init__(self, directory: str | os.PathLike, max_bytes: int, *, clock=time.time, level: int = 9,
                 window_log: int = 27, idle_s: float = 30.0):
        self.dir = Path(directory)
        self.max_bytes = int(max_bytes)
        self.clock, self.level, self.window_log, self.idle_s = clock, level, window_log, idle_s
        self.q: queue.Queue = queue.Queue(maxsize=self.QUEUE_MAX)
        self.dropped = 0                     # records lost: queue full, or the writer failed on them
        self.written = 0
        self.failed: str | None = None       # the first writer error since the last success (said once)
        self._fh = None
        self._path: Path | None = None
        self._hour: str | None = None
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    @classmethod
    def from_config(cls, cfg) -> "RequestCapture | None":
        """The config's "capture" object ({"dir": absolute path, "max_gib": number > 0}), or None when absent.
        Anything else is a ValueError (the start stops: a capture that silently does not run is worse than none)."""
        if cfg is None:
            return None
        if not isinstance(cfg, dict):
            raise ValueError('"capture" must be an object: {"dir": "/abs/path", "max_gib": 8}')
        unknown = sorted(set(cfg) - {"dir", "max_gib"})
        if unknown:
            raise ValueError(f'"capture": unknown key(s) {unknown} (it takes "dir" and "max_gib")')
        d, g = cfg.get("dir"), cfg.get("max_gib")
        if not isinstance(d, str) or not os.path.isabs(d):
            raise ValueError(f'"capture" "dir" must be an absolute path, not {d!r}')
        if isinstance(g, bool) or not isinstance(g, (int, float)) or not g > 0:
            raise ValueError(f'"capture" "max_gib" must be a number above 0, not {g!r}')
        if zstd is None:
            raise ValueError('"capture" needs Python 3.14 (compression.zstd)')
        return cls(d, int(g * (1 << 30)))

    # ---- the request path ----
    def record(self, rec: dict) -> None:
        """Queue one finished request's record.  Never blocks and never raises: a full queue drops it."""
        try:
            self.q.put_nowait(rec)
        except Exception:                    # queue.Full, or anything odd: the request must not notice
            self.dropped += 1

    def close(self, timeout: float = 30.0) -> None:
        """Write what is queued, compress the open file and stop the writer (tests; a server just exits)."""
        self.q.put(_STOP)
        self._thread.join(timeout)

    # ---- the writer thread ----
    def _run(self) -> None:
        self._recover()
        while True:
            try:
                rec = self.q.get(timeout=self.idle_s)
            except queue.Empty:
                rec = None
            try:
                if rec is _STOP:
                    self._finish()
                    return
                if rec is None:              # quiet: still close the hour when it turns
                    if self._hour is not None and _hour(self.clock()) != self._hour:
                        self._finish()
                    continue
                self._write(rec)
                self.failed = None
            except Exception as e:
                if rec is not None and rec is not _STOP:
                    self.dropped += 1
                if self.failed is None:
                    self.failed = repr(e)
                    print(f"[sfnx] capture: writing to {self.dir} failed ({e}); records are dropped until it works "
                          "again", flush=True)
                if rec is _STOP:
                    return

    def _write(self, rec: dict) -> None:
        now = self.clock()
        if self._hour is not None and _hour(now) != self._hour:
            self._finish()
        if self._fh is None:
            self._path = self.dir / f"capture-{time.strftime('%Y%m%dT%H%M%S', time.gmtime(now))}.jsonl"
            fd = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            self._fh = os.fdopen(fd, "a", encoding="utf-8")
            self._hour = _hour(now)
        self._fh.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n")
        self._fh.flush()
        self.written += 1

    def _finish(self) -> None:
        """Close the open file, compress it and keep the total under the cap."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            path, self._path, self._hour = self._path, None, None
            if path is not None:
                self._compress(path)
        self._cap()

    def _compress(self, path: Path) -> None:
        dst = path.with_name(path.name + ".zst")
        tmp = path.with_name(path.name + ".zst.part")
        opts = {zstd.CompressionParameter.compression_level: self.level,
                zstd.CompressionParameter.enable_long_distance_matching: 1,
                zstd.CompressionParameter.window_log: self.window_log}
        with open(path, "rb") as src, zstd.open(tmp, "wb", options=opts) as out:
            while chunk := src.read(CHUNK):  # a chunk at a time: the request threads keep running between them
                out.write(chunk)
        os.chmod(tmp, 0o600)
        os.replace(tmp, dst)
        path.unlink()

    def _recover(self) -> None:
        """Files a previous run left uncompressed (it stopped mid-hour), and half-written compressions."""
        for p in sorted(self.dir.glob("capture-*.jsonl.zst.part")):
            p.unlink(missing_ok=True)
        for p in sorted(self.dir.glob("capture-*.jsonl")):
            try:
                self._compress(p)
            except Exception as e:
                print(f"[sfnx] capture: could not compress {p.name} ({e}); left as it is", flush=True)
        self._cap()

    def _cap(self) -> None:
        done = sorted(self.dir.glob("capture-*.jsonl.zst"))   # names sort by start time
        total = sum(p.stat().st_size for p in done)
        if self._path is not None and self._path.exists():
            total += self._path.stat().st_size
        while done and total > self.max_bytes:
            oldest = done.pop(0)
            total -= oldest.stat().st_size
            oldest.unlink()
