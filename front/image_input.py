"""Bounded image sources and DeepSeek's encoder row geometry."""
import http.client
import ipaddress
import math
import os
import queue
import socket
import stat
import threading
import time
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

_download_slots = threading.BoundedSemaphore(8)


def read_local_image(source: str, root: Path | None, limit: int) -> bytes:
    if source.startswith("file://"):
        url = urlsplit(source)
        if url.netloc.lower() not in ("", "localhost"):
            raise ValueError("an image file must be on this computer: file://host/... is not read")
        source = unquote(url.path)
    if root is None:
        raise ValueError("local image paths are disabled")
    path = Path(os.path.abspath(root / source))
    try:
        relative = path.relative_to(root)
        if not relative.parts:
            raise ValueError
    except ValueError:
        raise ValueError("the image path must be inside vision.local_image_dir") from None
    # Walk from the approved directory using descriptors. Reject symlinks and
    # special files so a replaced path cannot escape the directory or block a read.
    flags = os.O_RDONLY | os.O_NOFOLLOW
    try:
        fd = os.open(root, flags | os.O_DIRECTORY)
        try:
            for i, part in enumerate(relative.parts):
                kind = os.O_DIRECTORY if i + 1 < len(relative.parts) else os.O_NONBLOCK
                child = os.open(part, flags | kind, dir_fd=fd)
                os.close(fd)
                fd = child
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("an image file must be a regular file")
            if info.st_size > limit:
                raise ValueError(f"the image file is over {limit >> 20} MiB")
            with os.fdopen(os.dup(fd), "rb") as file:
                data = file.read(limit + 1)
        finally:
            os.close(fd)
    except OSError as error:
        raise ValueError(f"the image could not be read from its configured directory ({error.strerror})") from None
    if len(data) > limit:
        raise ValueError(f"the image file is over {limit >> 20} MiB")
    return data


def _public_ip(host: str) -> bool:
    address = ipaddress.ip_address(host)
    address = getattr(address, "ipv4_mapped", None) or address
    return address.is_global and not address.is_multicast and not address.is_reserved


class ImageDownloadTimeout(ValueError):
    """The download or its request-wide budget ran out of time."""


class ImageDownloadBudget:
    """Wall time spent fetching URLs during one request, including time queued for a slot."""

    def __init__(self, seconds: float):
        self.remaining = seconds

    def fetch(self, url: str, limit: int, allow_private: bool) -> bytes:
        if self.remaining <= 0:
            raise ImageDownloadTimeout("the request's image downloads timed out")
        start = time.monotonic()
        try:
            return download_image(url, limit, self.remaining, allow_private)
        finally:
            self.remaining -= time.monotonic() - start


def download_image(url: str, limit: int, timeout: float, allow_private: bool = False) -> bytes:
    """Use a single deadline for DNS, all redirects, headers and the body."""
    deadline = time.monotonic() + timeout
    result = queue.Queue(maxsize=1)
    timed_out = f"the image URL timed out after {timeout:g} s"
    if not _download_slots.acquire(timeout=timeout):
        raise ImageDownloadTimeout(timed_out)

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("image download timed out")
        return left

    def fetch(url):
        too_big = f"the image URL's file is over {limit >> 20} MiB"
        for _ in range(6):
            u = urlsplit(url)
            if u.scheme not in ("http", "https") or not u.hostname or u.username is not None or u.password is not None:
                raise ValueError("an image URL must use HTTP(S) without credentials")
            if any(ord(c) < 32 or ord(c) == 127 for c in url):
                raise ValueError("invalid control character in image URL")
            port = u.port or (443 if u.scheme == "https" else 80)
            addresses = socket.getaddrinfo(u.hostname, port, type=socket.SOCK_STREAM)
            if not allow_private and any(not _public_ip(addr[4][0]) for addr in addresses):
                raise ValueError("an image URL must resolve to a public IP address")
            connection = (http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection)(
                u.hostname, port, timeout=remaining())
            # Connect to the address already checked above. HTTPS still uses the
            # URL hostname for SNI and certificate verification.
            def connect(_address, _timeout, _source_address):
                error = OSError("image URL has no addresses")
                for family, kind, proto, _, address in addresses:
                    sock = socket.socket(family, kind, proto)
                    try:
                        sock.settimeout(remaining())
                        sock.connect(address)
                        return sock
                    except OSError as exc:
                        sock.close()
                        error = exc
                raise error

            connection._create_connection = connect
            try:
                connection.connect()
                sock = connection.sock

                def interrupt():
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

                timer = threading.Timer(remaining(), interrupt)
                timer.daemon = True
                timer.start()
                try:
                    path = u.path or "/"
                    if u.query:
                        path += "?" + u.query
                    connection.request("GET", path, headers={"User-Agent": "sfnx", "Connection": "close"})
                    with connection.getresponse() as response:
                        if response.status in (301, 302, 303, 307, 308) and response.getheader("Location"):
                            url = urljoin(url, response.getheader("Location"))
                            continue
                        if response.status != 200:
                            raise ValueError(f"the image URL could not be read: HTTP Error {response.status}")
                        size = response.getheader("Content-Length", "")
                        if size.isdigit() and int(size) > limit:
                            raise ValueError(too_big)
                        data = response.read(limit + 1)
                        remaining()
                        if len(data) > limit:
                            raise ValueError(too_big)
                        return data
                finally:
                    timer.cancel()
            finally:
                connection.close()
        raise ValueError("too many redirects for the image URL")

    def work():
        try:
            remaining()
            result.put(fetch(url))
        except Exception as exc:
            result.put(exc)
        finally:
            _download_slots.release()

    worker = threading.Thread(target=work, daemon=True)
    try:
        worker.start()
    except RuntimeError:
        _download_slots.release()
        raise
    try:
        value = result.get(timeout=max(0, deadline - time.monotonic()))
    except queue.Empty:
        raise ImageDownloadTimeout(timed_out) from None
    if isinstance(value, TimeoutError) or (isinstance(value, Exception) and time.monotonic() >= deadline):
        raise ImageDownloadTimeout(timed_out) from None
    if isinstance(value, ValueError):
        raise value
    if isinstance(value, (OSError, http.client.HTTPException)):
        raise ValueError(f"the image URL could not be read: {value}") from None
    if isinstance(value, Exception):
        raise value
    return value


def deepseek_rows(width: int, height: int, max_rows: int, min_rows: int = 0) -> int:
    """Rows of the pinned deepseek41v projector, including delimiters and newlines."""
    patch, cell = 14, 42
    # deepseek41v reads min_pixels from the projector and clamps to the cap's area.
    min_pixels = min(min_rows * cell**2 or 295_936, max_rows * cell**2)

    def rows(w, h):
        return ((h + cell - 1) // cell) * ((w + cell - 1) // cell + 1) + 2

    if width * height < min_pixels:
        scale = math.sqrt(min_pixels / (width * height))
        width, height = int(width * scale), int(height * scale)
    w = (width + patch - 1) // patch * patch
    h = (height + patch - 1) // patch * patch
    if rows(w, h) <= max_rows:
        return rows(w, h)
    aspect = height / width
    wide = math.sqrt((max_rows - 2) / aspect + 0.25) - 0.5
    high = wide * aspect
    if wide < 1:
        return 2 * ((max_rows - 2) // 2) + 2
    if high < 1:
        return max_rows
    scale = min(math.floor(wide) * cell / width, math.floor(high) * cell / height)
    return rows(math.floor(width * scale / patch) * patch, math.floor(height * scale / patch) * patch)
