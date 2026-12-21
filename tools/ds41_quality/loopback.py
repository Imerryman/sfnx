# SPDX-License-Identifier: MIT
"""Canonical loopback origin and Linux accepted-socket ownership for recovery."""

from contextlib import suppress
import ipaddress
from pathlib import Path
import socket
import sys
from time import monotonic_ns, sleep
from urllib.parse import urlsplit


def endpoint(url: str) -> tuple[str, int]:
    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
        or parts.username is not None
        or parts.password is not None
        or not parts.port
        or not parts.hostname
        or "%" in parts.hostname
    ):
        raise ValueError("use an explicit numeric loopback HTTP origin with a port")
    address = ipaddress.ip_address(parts.hostname)
    if not address.is_loopback:
        raise ValueError("use an explicit numeric loopback HTTP origin with a port")
    return str(address), parts.port


def origin_url(origin: tuple[str, int]) -> str:
    address, port = origin
    return f"http://[{address}]:{port}" if ":" in address else f"http://{address}:{port}"


def process_start_ticks(pid: int) -> int:
    # The comm field may contain spaces and parentheses. Start time is field 22.
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])


def tcp_key(address, port, family):
    packed = socket.inet_pton(family, address)
    words = (packed[index : index + 4] for index in range(0, len(packed), 4))
    return "".join(f"{int.from_bytes(word, sys.byteorder):08X}" for word in words) + f":{port:04X}"


def connection_inodes(pid, local, remote, family):
    # /proc reports the accepted side's tuple. A dual-stack listener can take IPv4 via tcp6.
    variants = [(family, local[0], remote[0])]
    if family == socket.AF_INET:
        variants.append((socket.AF_INET6, f"::ffff:{local[0]}", f"::ffff:{remote[0]}"))
    for kind, local_address, remote_address in variants:
        table = "tcp6" if kind == socket.AF_INET6 else "tcp"
        key = (tcp_key(local_address, local[1], kind), tcp_key(remote_address, remote[1], kind))
        path = Path(f"/proc/{pid}/net/{table}")
        if table == "tcp6" and not path.exists():
            continue
        with path.open() as entries:
            next(entries, None)
            for line in entries:
                fields = line.split()
                if tuple(fields[1:3]) == key and fields[3] == "01" and fields[9] != "0":
                    yield f"socket:[{fields[9]}]"


def network_namespace(pid: int | None = None) -> list[int]:
    # The caller is the POST worker thread, whose namespace determines its TCP lookup.
    task = "thread-self" if pid is None else str(pid)
    entry = Path(f"/proc/{task}/ns/net").stat()
    if entry.st_dev < 0 or entry.st_ino <= 0:
        raise ValueError("network namespace identity unavailable")
    return [entry.st_dev, entry.st_ino]


def matching_network_namespace(pid: int) -> dict[str, list[int]]:
    client = network_namespace()
    frontend = network_namespace(pid)
    if client != frontend:
        raise ValueError("client and leased frontend are in different network namespaces")
    return {"client": client, "frontend": frontend}


def verify_peer(sock, lease, deadline_ns):
    """Verify an accepted socket in the leased frontend before sending any POST bytes."""
    local, remote = sock.getsockname(), sock.getpeername()
    if origin_url((remote[0], remote[1])) != lease["http_origin"]:
        raise ValueError("connected POST peer differs from the active lease origin")
    pid = lease["frontend_pid"]
    namespace = matching_network_namespace(pid)

    def check_processes():
        if (
            process_start_ticks(pid) != lease["frontend_start_ticks"]
            or process_start_ticks(lease["model_pid"]) != lease["model_start_ticks"]
        ):
            raise ValueError("current frontend or Model PID differs from the active lease")

    while monotonic_ns() < deadline_ns:
        check_processes()
        inodes = set(connection_inodes(pid, remote, local, sock.family))
        if inodes:
            for fd in Path(f"/proc/{pid}/fd").iterdir():
                with suppress(FileNotFoundError):
                    if str(fd.readlink()) in inodes and monotonic_ns() < deadline_ns:
                        check_processes()
                        if matching_network_namespace(pid) != namespace:
                            raise ValueError("network namespace changed during socket authorization")
                        return namespace
        sleep(0.01)
    raise TimeoutError("leased frontend did not own the connected POST socket before the deadline")
