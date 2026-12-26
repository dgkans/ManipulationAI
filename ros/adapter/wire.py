"""Length-prefixed JSON header plus raw bytes over a Unix socket. Standard library only, so both the ROS system
Python and the ML virtual environment can import it."""
import json
import socket
import struct


def send(sock, head, blob=b""):
    h = json.dumps(head).encode()
    sock.sendall(struct.pack("!II", len(h), len(blob)) + h + blob)


def _read(sock, n):
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise ConnectionError("peer closed the socket")
        buf += part
    return bytes(buf)


def recv(sock):
    a, b = struct.unpack("!II", _read(sock, 8))
    return json.loads(_read(sock, a)), _read(sock, b)


def connect(path, timeout):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(timeout)
    s.connect(path)
    return s


def serve(path, handler):
    """One client at a time; handler(head, blob) -> (head, blob)."""
    srv = socket.socket(socket.AF_UNIX)
    srv.bind(path)
    srv.listen(1)
    print("ready", flush=True)
    while True:
        c, _ = srv.accept()
        try:
            while True:
                send(c, *handler(*recv(c)))
        except (ConnectionError, OSError):
            c.close()
