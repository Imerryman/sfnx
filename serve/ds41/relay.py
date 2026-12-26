#!/usr/bin/env python3
"""A served engine's port on the host's loopback. The engine's container has no network, so nobody outside reaches its 127.0.0.1:8097; this passes connections through:

    relay.py CONTAINER [PORT]      on the box: listens on 127.0.0.1:PORT (8097) and nothing else, a `docker exec` for each connection; ends with the container
    relay.py in                    what runs inside for one connection: stdin and stdout to 127.0.0.1:8097

As hold.sh's SIDE it is called with OUT CONTAINER: then it also writes OUT/side.done when OUT/enough is there or MINUTES (90) are over, which ends the server."""
import os, select, socket, subprocess, sys, threading, time
from pathlib import Path


def inside():
    s = socket.create_connection(("127.0.0.1", 8097))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def up():
        while b := os.read(0, 65536): s.sendall(b)
        os._exit(0)   # the client has hung up: so does this, and the server stops writing
    threading.Thread(target=up, daemon=True).start()
    while b := s.recv(65536):
        while b: b = b[os.write(1, b):]


def one(conn, name):
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    p = subprocess.Popen(["docker", "exec", "-i", name, "python3", "-c", Path(__file__).read_text() + "\ninside()\n"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def up():
        try:
            while b := conn.recv(65536): p.stdin.write(b), p.stdin.flush()
        except OSError: pass
        try: p.stdin.close()   # (HTTP clients do not close one half: this one has hung up)
        except OSError: pass
    threading.Thread(target=up, daemon=True).start()
    try:
        while b := os.read(p.stdout.fileno(), 65536): conn.sendall(b)
    except OSError: pass
    for end in (lambda: conn.shutdown(socket.SHUT_RDWR), conn.close):
        try: end()
        except OSError: pass
    try: p.wait(5)
    except subprocess.TimeoutExpired: p.kill()


def main(name, port, out=None):
    up = lambda: subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True).stdout.strip() == "true"
    while not up(): time.sleep(1)
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port)); s.listen(64)
    begun, end = None, float("inf")
    while up():
        if select.select([s], [], [], 2)[0]:
            conn, _ = s.accept()
            threading.Thread(target=one, args=(conn, name), daemon=True).start()
        if out and not begun and list(out.glob("*.ready")): begun, end = time.time(), time.time() + 60 * float(os.environ.get("MINUTES", "90"))   # (they count from when the server answers)
        if out and ((out / "enough").exists() or time.time() > end): (out / "side.done").touch()


if __name__ == "__main__" and len(sys.argv) > 1:
    if sys.argv[1] == "in": inside()
    elif Path(sys.argv[1]).is_dir(): main(sys.argv[2], int(os.environ.get("RELAY_PORT", "8097")), Path(sys.argv[1]))
    else: main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8097)
