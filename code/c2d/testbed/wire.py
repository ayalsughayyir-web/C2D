"""Message formats and signing for the E10-lite emulation.

The signing keys are synthetic test keys derived from a fixed public label (no real secret is involved): HMAC-SHA256, tag
truncated to 16 bytes, one key per edge site and one key for the cloud.

edge_cloud  : the edge aggregates the three counters of a slot into ONE compact binary message (25 bytes + 16-byte tag), keeps a
              store-and-forward buffer while the uplink is cut, and verifies the signed decision it receives.
cloud_only  : the edge is a forwarder: every counter reading is its own signed JSON message (3 per site and slot), nothing is
              buffered while the uplink is cut (readings produced during a cut are lost).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import struct

TAG = 16
_HDR = struct.Struct(">BIQfff")
KINDS = ("snap", "in", "out")


def key(role: str) -> bytes:
    return hashlib.sha256(("c2d-e10-lite-test-key/" + role).encode()).digest()


def _tag(k: bytes, data: bytes) -> bytes:
    return hmac.new(k, data, hashlib.sha256).digest()[:TAG]


def verify(k: bytes, data: bytes, tag: bytes) -> bool:
    return hmac.compare_digest(_tag(k, data), tag)


def pack_slot(site: int, slot: int, produced_ns: int, y: tuple[float, float, float]) -> bytes:
    body = _HDR.pack(site, slot, produced_ns, *y)
    return body + _tag(key(f"site{site}"), body)


def unpack_slot(msg: bytes) -> tuple[int, int, int, tuple[float, float, float]] | None:
    body, tag = msg[:-TAG], msg[-TAG:]
    site, slot, ns, a, b, c = _HDR.unpack(body)
    if not verify(key(f"site{site}"), body, tag):
        return None
    return site, slot, ns, (a, b, c)


def pack_reading(site: int, slot: int, kind: str, produced_ns: int, v: float) -> bytes:
    body = json.dumps({"site": site, "slot": slot, "kind": kind, "ts": produced_ns, "v": None if math.isnan(v) else v},
                      separators=(",", ":")).encode()
    return body + _tag(key(f"site{site}"), body)


def unpack_reading(msg: bytes) -> tuple[int, int, str, int, float] | None:
    body, tag = msg[:-TAG], msg[-TAG:]
    d = json.loads(body)
    if not verify(key(f"site{d['site']}"), body, tag):
        return None
    return d["site"], d["slot"], d["kind"], d["ts"], float("nan") if d["v"] is None else float(d["v"])


def pack_decision(d: dict) -> bytes:
    body = json.dumps(d, separators=(",", ":")).encode()
    return body + _tag(key("cloud"), body)


def unpack_decision(msg: bytes) -> dict | None:
    body, tag = msg[:-TAG], msg[-TAG:]
    if not verify(key("cloud"), body, tag):
        return None
    return json.loads(body)
