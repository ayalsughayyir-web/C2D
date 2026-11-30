"""Minimal MQTT 3.1.1 broker and client (standard library only) for the E10-lite process-level emulation.

Scope (stated so nobody mistakes it for Mosquitto): CONNECT/CONNACK, PUBLISH at QoS 0 and QoS 1 (PUBACK), SUBSCRIBE/SUBACK with
the '+' and '#' wildcards, PINGREQ/PINGRESP, DISCONNECT. No retained messages, no will, no persistent sessions, no TLS. A client that
subscribes to a topic receives each PUBLISH on a matching filter exactly once per matching subscription filter set. The wire format
is the standard one, so the client also works against Mosquitto. The broker counts the bytes of every PUBLISH packet per topic
prefix, which E10-lite reports as bytes on the wire.
"""
from __future__ import annotations

import socket
import struct
import threading
import time
from collections import defaultdict

CONNECT, CONNACK, PUBLISH, PUBACK, SUBSCRIBE, SUBACK, PINGREQ, PINGRESP, DISCONNECT = 1, 2, 3, 4, 8, 9, 12, 13, 14


def _enc_len(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n % 128
        n //= 128
        out.append(b | (128 if n else 0))
        if not n:
            return bytes(out)


def _enc_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack(">H", len(b)) + b


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


def read_packet(sock: socket.socket) -> tuple[int, int, bytes, int]:
    """Returns (type, flags, body, total_wire_bytes)."""
    first = _recv_exact(sock, 1)[0]
    mult, ln, used = 1, 0, 1
    while True:
        b = _recv_exact(sock, 1)[0]
        used += 1
        ln += (b & 127) * mult
        if not b & 128:
            break
        mult *= 128
    body = _recv_exact(sock, ln) if ln else b""
    return first >> 4, first & 15, body, used + ln


def packet(ptype: int, flags: int, body: bytes) -> bytes:
    return bytes([(ptype << 4) | flags]) + _enc_len(len(body)) + body


def topic_matches(filt: str, topic: str) -> bool:
    f, t = filt.split("/"), topic.split("/")
    for i, p in enumerate(f):
        if p == "#":
            return True
        if i >= len(t) or (p != "+" and p != t[i]):
            return False
    return len(f) == len(t)


class Broker:
    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.listen(64)
        self.port = self.sock.getsockname()[1]
        self.lock = threading.Lock()
        self.subs: dict[socket.socket, list[str]] = {}
        self.wlocks: dict[socket.socket, threading.Lock] = {}
        self.bytes_in: dict[str, int] = defaultdict(int)
        self.bytes_out: dict[str, int] = defaultdict(int)
        self.n_in: dict[str, int] = defaultdict(int)
        self.running = True
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        self.sock.settimeout(0.5)
        while self.running:
            try:
                c, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    @staticmethod
    def _bucket(topic: str) -> str:
        return "/".join(topic.split("/")[:2])

    def _send(self, c: socket.socket, data: bytes) -> None:
        with self.wlocks[c]:
            c.sendall(data)

    def _serve(self, c: socket.socket) -> None:
        with self.lock:
            self.wlocks[c] = threading.Lock()
        try:
            while self.running:
                ptype, flags, body, wire = read_packet(c)
                if ptype == CONNECT:
                    self._send(c, packet(CONNACK, 0, b"\x00\x00"))
                elif ptype == PUBLISH:
                    qos = (flags >> 1) & 3
                    tl = struct.unpack(">H", body[:2])[0]
                    topic = body[2:2 + tl].decode("utf-8")
                    pos = 2 + tl
                    pid = b""
                    if qos:
                        pid, pos = body[pos:pos + 2], pos + 2
                        self._send(c, packet(PUBACK, 0, pid))
                    payload = body[pos:]
                    out = packet(PUBLISH, 0, _enc_str(topic) + payload)
                    with self.lock:
                        b = self._bucket(topic)
                        self.bytes_in[b] += wire
                        self.n_in[b] += 1
                        targets = [s for s, fl in self.subs.items() if any(topic_matches(f, topic) for f in fl)]
                        self.bytes_out[b] += len(out) * len(targets)
                    for s in targets:
                        try:
                            self._send(s, out)
                        except OSError:
                            pass
                elif ptype == SUBSCRIBE:
                    pid, pos, codes = body[:2], 2, bytearray()
                    while pos < len(body):
                        tl = struct.unpack(">H", body[pos:pos + 2])[0]
                        f = body[pos + 2:pos + 2 + tl].decode("utf-8")
                        pos += 2 + tl + 1
                        with self.lock:
                            self.subs.setdefault(c, []).append(f)
                        codes.append(0)
                    self._send(c, packet(SUBACK, 0, pid + bytes(codes)))
                elif ptype == PINGREQ:
                    self._send(c, packet(PINGRESP, 0, b""))
                elif ptype == DISCONNECT:
                    break
        except (ConnectionError, OSError):
            pass
        finally:
            with self.lock:
                self.subs.pop(c, None)
            try:
                c.close()
            except OSError:
                pass

    def stats(self) -> dict:
        with self.lock:
            return {"bytes_in": dict(self.bytes_in), "bytes_out": dict(self.bytes_out), "n_in": dict(self.n_in)}

    def close(self) -> None:
        self.running = False
        try:
            self.sock.close()
        except OSError:
            pass


class Client:
    """Blocking-connect client with a receive thread; `on_message(topic, payload, t_recv_ns)` is called from that thread."""

    def __init__(self, client_id: str, host: str, port: int, on_message=None):
        self.client_id, self.host, self.port, self.on_message = client_id, host, port, on_message
        self.sock: socket.socket | None = None
        self._pid = 0
        self._wl = threading.Lock()
        self.bytes_sent = 0

    def connect(self) -> None:
        self.sock = socket.create_connection((self.host, self.port), timeout=10)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        body = _enc_str("MQTT") + bytes([4, 2]) + struct.pack(">H", 60) + _enc_str(self.client_id)
        self.sock.sendall(packet(CONNECT, 0, body))
        t, _, b, _ = read_packet(self.sock)
        if t != CONNACK or b[1] != 0:
            raise ConnectionError("CONNACK refused")
        self.sock.settimeout(None)
        threading.Thread(target=self._loop, args=(self.sock,), daemon=True).start()

    def _loop(self, sock: socket.socket) -> None:
        try:
            while True:
                ptype, flags, body, _ = read_packet(sock)
                if ptype == PUBLISH:
                    t_ns = time.time_ns()
                    tl = struct.unpack(">H", body[:2])[0]
                    topic = body[2:2 + tl].decode("utf-8")
                    pos = 2 + tl + (2 if (flags >> 1) & 3 else 0)
                    if self.on_message:
                        self.on_message(topic, body[pos:], t_ns)
        except (ConnectionError, OSError):
            return

    def subscribe(self, filt: str) -> None:
        self._pid += 1
        with self._wl:
            self.sock.sendall(packet(SUBSCRIBE, 2, struct.pack(">H", self._pid) + _enc_str(filt) + b"\x00"))
        time.sleep(0.05)

    def publish(self, topic: str, payload: bytes) -> int:
        data = packet(PUBLISH, 0, _enc_str(topic) + payload)
        with self._wl:
            self.sock.sendall(data)
        self.bytes_sent += len(data)
        return len(data)

    def drop(self) -> None:
        """Simulate a lost uplink: close the TCP connection without DISCONNECT."""
        s, self.sock = self.sock, None
        try:
            s.close()
        except OSError:
            pass

    def close(self) -> None:
        try:
            with self._wl:
                self.sock.sendall(packet(DISCONNECT, 0, b""))
        except (OSError, AttributeError):
            pass
        self.drop()
