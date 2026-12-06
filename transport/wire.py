"""Binary tensor frame and request signing shared by stage servers and clients.

Frame layout (little-endian)::

    b"CST1" | uint32 header_length | JSON header | payload bytes

The header names the dtype, shape, payload size, and SHA-256 digest. It can
also carry pipeline context such as the checkpoint revision, session ID, and
token position, which every stage validates before computing on the tensor.
"""

import hashlib
import hmac
import json
import math
import struct
import time

MAGIC = b"CST1"
PREFIX = struct.Struct("<4sI")
MAX_HEADER_BYTES = 16 * 1024
DTYPE_SIZES = {"f32": 4, "f16": 2, "bf16": 2, "i64": 8, "i32": 4, "u8": 1}
CONTEXT_KEYS = ("revision", "session", "position", "stage", "options")
SIGNATURE_VERSION = "v1"
DEFAULT_CLOCK_SKEW = 60

TIMESTAMP_HEADER = "X-Stage-Timestamp"
DIGEST_HEADER = "X-Stage-Content-SHA256"
SIGNATURE_HEADER = "X-Stage-Signature"


class FrameError(ValueError):
    """A frame is malformed, inconsistent, or corrupted."""


def encode(payload, dtype, shape, **context):
    payload = bytes(payload)
    if dtype not in DTYPE_SIZES:
        raise FrameError(f"unsupported dtype {dtype!r}")
    shape = [int(dim) for dim in shape]
    if any(dim < 0 for dim in shape):
        raise FrameError("shape dimensions must be non-negative")
    expected = math.prod(shape) * DTYPE_SIZES[dtype]
    if expected != len(payload):
        raise FrameError(f"payload has {len(payload)} bytes, shape needs {expected}")
    header = {
        "dtype": dtype,
        "shape": shape,
        "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    for key in CONTEXT_KEYS:
        if context.get(key) is not None:
            header[key] = context[key]
    unknown = set(context) - set(CONTEXT_KEYS)
    if unknown:
        raise FrameError(f"unknown context keys {sorted(unknown)}")
    raw = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    if len(raw) > MAX_HEADER_BYTES:
        raise FrameError("frame header is too large")
    return PREFIX.pack(MAGIC, len(raw)) + raw + payload


def decode(frame):
    """Return (header, payload) after checking structure, size, and digest."""
    view = memoryview(frame)
    if len(view) < PREFIX.size:
        raise FrameError("frame is shorter than its prefix")
    magic, header_length = PREFIX.unpack_from(view)
    if magic != MAGIC:
        raise FrameError("bad frame magic")
    if header_length > MAX_HEADER_BYTES or PREFIX.size + header_length > len(view):
        raise FrameError("bad frame header length")
    try:
        header = json.loads(bytes(view[PREFIX.size:PREFIX.size + header_length]))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FrameError("frame header is not JSON") from error
    if not isinstance(header, dict):
        raise FrameError("frame header must be an object")
    payload = view[PREFIX.size + header_length:]
    dtype, shape = header.get("dtype"), header.get("shape")
    if dtype not in DTYPE_SIZES:
        raise FrameError(f"unsupported dtype {dtype!r}")
    if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise FrameError("bad frame shape")
    expected = math.prod(shape) * DTYPE_SIZES[dtype]
    if header.get("nbytes") != expected or len(payload) != expected:
        raise FrameError(f"payload has {len(payload)} bytes, header declares {expected}")
    if hashlib.sha256(payload).hexdigest() != header.get("sha256"):
        raise FrameError("payload digest mismatch")
    return header, payload


def check_context(header, **expected):
    """Raise FrameError if any given pipeline context value differs."""
    for key, value in expected.items():
        if value is not None and header.get(key) != value:
            raise FrameError(f"{key} mismatch: expected {value!r}, got {header.get(key)!r}")


def body_digest(body):
    return hashlib.sha256(body).hexdigest()


def _message(timestamp, method, path, digest, length):
    return f"{SIGNATURE_VERSION}\n{timestamp}\n{method}\n{path}\n{length}\n{digest}".encode()


def sign(key, method, path, body, timestamp=None):
    """Return request headers that authenticate one body for one path."""
    timestamp = str(int(time.time() if timestamp is None else timestamp))
    digest = body_digest(body)
    mac = hmac.new(key, _message(timestamp, method, path, digest, len(body)), hashlib.sha256)
    return {
        TIMESTAMP_HEADER: timestamp,
        DIGEST_HEADER: digest,
        SIGNATURE_HEADER: f"{SIGNATURE_VERSION}={mac.hexdigest()}",
    }


def verify_headers(key, method, path, headers, length, now=None, skew=DEFAULT_CLOCK_SKEW):
    """Check a signature before reading the body. Return the claimed body digest.

    The signature covers the timestamp, method, path, length, and body digest,
    so a bad credential is rejected without reading a large payload. The caller
    must compare the claimed digest with the body it reads.
    """
    timestamp = headers.get(TIMESTAMP_HEADER, "")
    digest = headers.get(DIGEST_HEADER, "")
    signature = headers.get(SIGNATURE_HEADER, "")
    if not (timestamp.isascii() and timestamp.isdecimal()) or len(digest) != 64:
        return None
    now = time.time() if now is None else now
    if abs(now - int(timestamp)) > skew:
        return None
    mac = hmac.new(key, _message(timestamp, method, path, digest, length), hashlib.sha256)
    if not hmac.compare_digest(signature, f"{SIGNATURE_VERSION}={mac.hexdigest()}"):
        return None
    return digest
