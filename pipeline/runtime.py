"""Stage runtime and coordinator for a chained layer pipeline over HTTPS.

The coordinator lives with stage 0. For each step it runs stage 0 locally
and posts the activations to stage 1, which runs its layers and posts to
stage 2, and so on. The last stage applies the head, picks the next token,
and the answer returns along the chain. Every stage checks the checkpoint
revision, its stage index, the session, and the token position, so a stage
that restarted or evicted a session answers 409 instead of computing on
missing state. The coordinator then replays the session from position 0.
"""

import collections
import re
import os
import threading
import time
import uuid

import torch

from transport import wire
from transport.client import StageClient, StageError
from transport.server import RouteError

WIRE_DTYPES = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}
TORCH_TO_WIRE = {v: k for k, v in WIRE_DTYPES.items()}
INT_DTYPES = {"i64": torch.int64, "i32": torch.int32}


def to_bytes(tensor):
    tensor = tensor.contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().tobytes()
    return tensor.numpy().tobytes()


def from_bytes(payload, dtype, shape):
    if dtype == "bf16":
        return torch.frombuffer(bytearray(payload), dtype=torch.int16).view(torch.bfloat16).reshape(shape)
    torch_dtype = WIRE_DTYPES.get(dtype) or INT_DTYPES[dtype]
    return torch.frombuffer(bytearray(payload), dtype=torch_dtype).reshape(shape)


def process_memory():
    """Current and peak resident memory of this process, and the cgroup limit, in bytes."""
    memory = {}
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    memory["rss" if line.startswith("VmRSS") else "peak_rss"] = int(line.split()[1]) * 1024
    except OSError:
        pass
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.peak"):
        try:
            raw = open(path).read().strip()
            memory["cgroup_" + path.rsplit(".", 1)[1]] = None if raw == "max" else int(raw)
        except (OSError, ValueError):
            pass
    return memory


def sample(logits, options, position):
    """Greedy unless temperature > 0. Seeded per position so replays repeat."""
    temperature = float(options.get("temperature") or 0)
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    top_p = float(options.get("top_p") or 1.0)
    if top_p < 1.0:
        ordered, index = probs.sort(-1, descending=True)
        keep = ordered.cumsum(-1) - ordered < top_p
        probs = torch.zeros_like(probs).scatter(-1, index, ordered * keep)
    generator = torch.Generator().manual_seed(int(options.get("seed") or 0) * 1_000_003 + position)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


DEFAULT_COOLDOWN_S = 30.0   # a 429 without Retry-After
MAX_COOLDOWN_S = 3600.0


class StageRuntime:
    """One stage's compute and its link to the next stage.

    A 429 from the next stage (the Hugging Face ingress answers Space-to-Space
    calls with one) starts a cooldown for that hop: until Retry-After has passed,
    forward and chain calls fail at once with RouteError(429, retry_after=remaining)
    instead of sending another request, and the previous stage cools down in turn.
    """

    def __init__(self, stage, manifest, next_url=None, next_key=None, next_cafile=None,
                 next_timeout=120.0, next_hf_token=None, max_sessions=16, wire_dtype="f32"):
        self.stage, self.manifest = stage, manifest
        self.index, self.count = manifest["stage"], manifest["stages"]
        self.revision = manifest["revision"]
        self.first, self.last = stage.first, stage.last
        self.sessions = collections.OrderedDict()
        self.max_sessions = max_sessions
        self.wire_dtype = wire_dtype
        self.lock = threading.Lock()
        self.instance = uuid.uuid4().hex[:16]
        self.settings = {}
        self.next = None
        self.cooldown_until, self.cooldown_reason = 0.0, ""
        self.limited = 0     # 429 answers received from the next stage
        self.suppressed = 0  # calls not sent because of a cooldown
        if not self.last:
            if not next_url:
                raise ValueError(f"stage {self.index} of {self.count} needs a next stage URL")
            self.local = threading.local()
            self.next = dict(url=next_url, key=next_key, cafile=next_cafile, timeout=next_timeout,
                             hf_token=next_hf_token)

    def client(self):
        client = getattr(self.local, "client", None)
        if client is None:
            n = self.next
            client = StageClient(n["url"], n["key"], timeout=n["timeout"], cafile=n["cafile"], hf_token=n["hf_token"])
            self.local.client = client
        return client

    def cooldown_remaining(self):
        """Seconds until the next stage may be called again; 0 when not cooling down."""
        return max(self.cooldown_until - time.monotonic(), 0.0)

    def _check_cooldown(self):
        remaining = self.cooldown_remaining()
        if remaining > 0:
            self.suppressed += 1
            raise RouteError(429, f"stage {self.index + 1} rate-limited, not called for {remaining:.0f} s: "
                                  f"{self.cooldown_reason}", retry_after=remaining)

    def _rate_limited(self, error):
        """Start (or extend) the cooldown for a 429 from the next stage; return the RouteError to raise."""
        wait = error.retry_after if error.retry_after is not None else DEFAULT_COOLDOWN_S
        wait = min(max(wait, 1.0), MAX_COOLDOWN_S)
        with self.lock:
            self.limited += 1
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + wait)
            self.cooldown_reason = error.detail[:200]
        return RouteError(429, f"stage {self.index + 1} rate-limited: {error.detail[:200]}",
                          retry_after=self.cooldown_remaining())

    def routes(self):
        return {"/v1/forward": self.forward_route, "/v1/chain": self.chain_route}

    # Inbound -----------------------------------------------------------

    def forward_route(self, header, payload):
        if header.get("revision") != self.revision:
            raise RouteError(409, f"revision mismatch: stage has {self.revision}")
        if header.get("stage") != self.index:
            raise RouteError(409, f"frame for stage {header.get('stage')} reached stage {self.index}")
        x = from_bytes(payload, header["dtype"], header["shape"])
        if not self.first:  # the wire dtype can differ from this stage's compute dtype
            x = x.to(getattr(self.stage, "compute_dtype", x.dtype))
        payload, dtype, shape, context = self.step(header["session"], header["position"], x,
                                                   header.get("options") or {})
        return wire.encode(payload, dtype, shape, **context), {}

    def describe(self):
        """What this stage serves: checkpoint identity and its place in the layer layout."""
        return {"stage": self.index, "stages": self.count, "instance": self.instance,
                "model": self.manifest.get("model"), "revision": self.revision,
                "layers": [self.manifest["start"], self.manifest["end"]], "total_layers": self.manifest["layers"],
                "settings": self.settings, "memory": process_memory()}

    def chain_route(self, header, payload):
        """Describe this stage and every stage after it, within the caller's time budget."""
        started = time.monotonic()
        budget = float((header.get("options") or {}).get("budget_s") or 0) or None
        chain = [self.describe()]
        if self.next:
            self._check_cooldown()
            n = self.next
            remaining = n["timeout"] if budget is None else max(budget - (time.monotonic() - started) - 0.25, 0.5)
            client = StageClient(n["url"], n["key"], timeout=min(n["timeout"], remaining), cafile=n["cafile"],
                                 hf_token=n["hf_token"])
            try:
                options = {"budget_s": remaining} if budget is not None else {}
                downstream, _, _ = client.chain(wire.encode(b"", "u8", [0], stage=self.index + 1, options=options))
            except StageError as error:
                if error.status == 429:
                    raise self._rate_limited(error) from error
                raise
            finally:
                client.close()
            chain += downstream["options"]["chain"]
        return wire.encode(b"", "u8", [0], options={"chain": chain}), {}

    # Compute -----------------------------------------------------------

    def step(self, session, position, x, options):
        """Run this stage and everything after it. Returns wire.encode arguments."""
        if self.next:
            self._check_cooldown()  # before compute, so a rate-limited hop costs nothing
        started = time.perf_counter()
        with self.lock:
            cache = self.sessions.get(session)
            if position == 0:
                cache = self.stage.new_cache()
            elif cache is None:
                raise RouteError(409, f"session-lost: stage {self.index} has no session {session}")
            elif cache.length != position:
                # Speculative decoding drops rejected draft tokens by rewinding.
                if not (options.get("rewind") and position < cache.length):
                    raise RouteError(409, f"session-lost: stage {self.index} is at {cache.length}, not {position}")
                cache.length = position
            self.sessions[session] = cache
            self.sessions.move_to_end(session)
            while len(self.sessions) > self.max_sessions:
                self.sessions.popitem(last=False)
            out = self.stage(x, cache, logits_for="all" if options.get("all_tokens") else "last")
            kv_bytes = cache.nbytes()
        compute_ms = (time.perf_counter() - started) * 1000
        mine = {"stage": self.index, "compute_ms": round(compute_ms, 3), "kv_bytes": kv_bytes,
                "tokens": int(x.shape[1])}
        if self.last:
            logits = out[:, -1]
            if options.get("all_tokens"):
                # Greedy choice after every input position, for draft verification.
                result = {"tokens": out[0].argmax(-1).tolist(), "timings": [mine]}
            else:
                tokens = sample(logits, options, position + x.shape[1])
                result = {"tokens": tokens.tolist(), "timings": [mine]}
            if options.get("logits"):
                return to_bytes(logits.float()), "f32", list(logits.shape), dict(options=result)
            return b"", "u8", [0], dict(options=result)
        wire_dtype = options.get("wire") or self.wire_dtype
        hidden = out.to(WIRE_DTYPES[wire_dtype])
        frame = wire.encode(to_bytes(hidden), wire_dtype, list(hidden.shape), revision=self.revision,
                            session=session, position=position, stage=self.index + 1, options=options)
        sent = time.perf_counter()
        try:
            header, payload, timing = self.client().forward(frame)
        except StageError as error:
            if error.status == 409:
                raise RouteError(409, error.detail) from error
            if error.status == 429:
                raise self._rate_limited(error) from error
            raise RouteError(502, f"stage {self.index + 1} failed: {error}") from error
        except (OSError, TimeoutError) as error:
            self.client().close()
            raise RouteError(504 if isinstance(error, TimeoutError) else 502,
                             f"stage {self.index + 1} unreachable: {type(error).__name__}") from error
        mine["next_ms"] = round((time.perf_counter() - sent) * 1000, 3)
        mine["bytes_out"] = len(frame)
        result = dict(header["options"])
        result["timings"] = [mine] + result["timings"]
        return bytes(payload), header["dtype"], header["shape"], dict(options=result)

    def chain(self, budget_s=None):
        """Instance, revision, and layers of this stage and every stage after it.

        budget_s bounds the whole walk: each hop gets what is left of it.
        """
        header = {"options": {"budget_s": budget_s}} if budget_s else {}
        return wire.decode(self.chain_route(header, b"")[0])[0]["options"]["chain"]


IMMUTABLE_REVISION = re.compile(r"^[0-9a-f]{40}$")


def verify_chain(chain, expected_ranges=None):
    """Problems that make a stage chain unfit to serve; an empty list means ready.

    The chain must hold every stage 0..N-1 exactly once, in order, all built from
    the same model at the same immutable commit (a 40-character hex revision, not
    a branch or tag), with layer ranges that start at 0, meet end to end without
    gaps or overlaps, and end at the model's last layer. If expected_ranges is
    given (e.g. "0-11,11-22,22-33,33-36"), the ranges must match it exactly.
    """
    if not chain:
        return ["no stages answered"]
    problems = []
    first = chain[0]
    count, total = first.get("stages"), first.get("total_layers")
    checkpoint = str(first.get("revision", "")).split(":")[0]
    if not IMMUTABLE_REVISION.match(checkpoint):
        problems.append(f"revision {checkpoint!r} is not an immutable 40-character commit hash")
    indices = [entry.get("stage") for entry in chain]
    if indices != list(range(len(chain))):
        problems.append(f"stages answered in order {indices}, expected {list(range(len(chain)))}")
    if count is not None and len(chain) != count:
        problems.append(f"{len(chain)} of {count} stages answered")
    for entry in chain[1:]:
        for key in ("model", "revision", "stages", "total_layers"):
            if entry.get(key) != first.get(key):
                problems.append(f"stage {entry.get('stage')} has {key} {entry.get(key)!r}, stage 0 has {first.get(key)!r}")
    end = 0
    for entry in chain:
        start, stop = entry.get("layers", [None, None])
        if start is None or stop is None or start >= stop:
            problems.append(f"stage {entry.get('stage')} has an empty layer range {entry.get('layers')}")
        elif start < end:
            problems.append(f"stage {entry.get('stage')} layers {start}-{stop} overlap the previous stage, which ends at {end}")
        elif start > end:
            problems.append(f"layers {end}-{start} are missing before stage {entry.get('stage')}")
        end = stop if stop is not None else end
    if total is not None and end != total:
        problems.append(f"layers {end}-{total} are missing after the last stage")
    if expected_ranges:
        got = ",".join(f"{e['layers'][0]}-{e['layers'][1]}" for e in chain)
        if got != expected_ranges:
            problems.append(f"layout {got} differs from the configured {expected_ranges}")
    return problems


class SessionLost(RuntimeError):
    pass


class StageUnavailable(RuntimeError):
    pass


class RateLimited(StageUnavailable):
    """A hop is cooling down after a 429. Not retried: the caller gets 503 with retry_after."""

    def __init__(self, message, retry_after):
        super().__init__(message)
        self.retry_after = retry_after


class ReplayMismatch(RuntimeError):
    """A replayed call returned different tokens than the original call."""


class Ledger:
    """Every call one request made to the chain, so lost stage state can be rebuilt exactly.

    Each entry is (position, tokens, options, returned tokens). Replaying the same
    calls in the same order gives every stage the same batch shapes as before, so
    shape-dependent kernels (int8 kernel vs dequantize, bf16 vs fp32 for small
    batches) produce the same cache. Replaying generated tokens as one prefill
    batch does not: with int8w weights that changed greedy output.
    """

    def __init__(self, coordinator, session):
        self.coordinator, self.session, self.calls = coordinator, session, []

    def call(self, position, tokens, options):
        result = self.coordinator._call(self.session, position, tokens, options)
        self.calls.append((position, list(tokens), dict(options), list(result["tokens"])))
        return result

    def replay(self):
        for index, (position, tokens, options, expected) in enumerate(self.calls):
            got = self.coordinator._call(self.session, position, tokens, options)["tokens"]
            if got != expected:
                raise ReplayMismatch(f"replayed call {index} at position {position} returned {got[:4]}, "
                                     f"not {expected[:4]}")


class Coordinator:
    """Generation loop on stage 0. Thread-safe; one session per request."""

    def __init__(self, runtime, prefill_chunk=512, max_replays=3, unavailable_seconds=60.0):
        if not runtime.first:
            raise ValueError("the coordinator runs with stage 0")
        self.runtime = runtime
        self.prefill_chunk = prefill_chunk
        self.max_replays = max_replays
        self.unavailable_seconds = unavailable_seconds
        self.replays = 0

    def _call(self, session, position, tokens, options):
        x = torch.tensor([tokens], dtype=torch.int64)
        try:
            payload, dtype, shape, context = self.runtime.step(session, position, x, options)
        except RouteError as error:
            if error.status == 409 and "session-lost" in str(error):
                raise SessionLost(str(error)) from error
            if error.status == 429:
                raise RateLimited(str(error), error.retry_after or DEFAULT_COOLDOWN_S) from error
            if error.status in (502, 504):
                raise StageUnavailable(str(error)) from error
            raise
        result = context["options"]
        if dtype == "f32":
            result["logits"] = from_bytes(payload, dtype, shape)
        return result

    def _prefill(self, ledger, tokens, options):
        result, chunks = None, []
        for start in range(0, len(tokens), self.prefill_chunk):
            result = ledger.call(start, tokens[start:start + self.prefill_chunk], options)
            chunks.append(result.get("timings", []))
        if result is not None:
            result["prefill_chunks"] = chunks
        return result

    def _recover(self, error, replays, emitted):
        """Count a replay; wait for the chain if a stage is down. Raises when out of replays.

        A rate-limited hop fails the request at once, streaming or not.
        A request that has emitted nothing fails at once when a stage is unavailable,
        so a new request gets a bounded 503 instead of waiting for the chain. A request
        that is already streaming waits up to unavailable_seconds and then replays.
        """
        if isinstance(error, RateLimited) or (isinstance(error, StageUnavailable) and not emitted):
            raise error  # a cooldown outlasts any replay; waiting would only hold the client
        self.replays += 1
        if replays > self.max_replays:
            raise error
        if isinstance(error, StageUnavailable):
            self._wait_for_chain()

    def generate(self, prompt, max_tokens, options=None, stop=(), on_step=None):
        """Yield generated token IDs. on_step(result) receives per-step timings.

        After a stage loses this session, every stage's cache is rebuilt by
        replaying the recorded calls with their original prefill and decode
        boundaries, then generation continues where it stopped.
        """
        options = dict(options or {})
        ledger = Ledger(self, uuid.uuid4().hex)
        generated, replays = [], 0
        while True:
            try:
                if not generated:
                    ledger.calls.clear()  # nothing was emitted: start over
                    result = self._prefill(ledger, prompt, options)
                    if on_step:
                        on_step(result)
                    generated.append(result["tokens"][0])
                    yield generated[-1]
                else:
                    ledger.replay()
                while generated[-1] not in stop and len(generated) < max_tokens:
                    position = len(prompt) + len(generated) - 1
                    result = ledger.call(position, [generated[-1]], options)
                    if on_step:
                        on_step(result)
                    generated.append(result["tokens"][0])
                    yield generated[-1]
                return
            except (SessionLost, StageUnavailable) as error:
                replays += 1
                self._recover(error, replays, bool(generated))

    def speculate(self, prompt, max_tokens, draft, k=4, stop=(), on_step=None, stats=None):
        """Greedy speculative decoding with a local draft model. Yields token IDs.

        The draft proposes k tokens; one pipeline pass scores the last accepted
        token plus the k proposals and returns the target's greedy token after
        each. The longest agreeing prefix is kept, plus the target's own next
        token, so the output equals plain greedy decoding of the target.
        Rejected positions are dropped by rewinding every stage's cache.
        After state loss the recorded verify batches are replayed as they were.
        """
        stats = stats if stats is not None else {}
        stats.update(rounds=0, proposed=0, accepted=0, draft_ms=0.0, verify_ms=0.0)
        ledger = Ledger(self, uuid.uuid4().hex)
        verify = {"all_tokens": True, "rewind": True}
        generated, replays = [], 0
        while True:
            try:
                if not generated:
                    ledger.calls.clear()
                    result = self._prefill(ledger, prompt, {})
                    if on_step:
                        on_step(result)
                    generated.append(result["tokens"][0])
                    yield generated[-1]
                else:
                    ledger.replay()
                d_cache = draft.new_cache()
                with torch.inference_mode():
                    draft(torch.tensor([prompt + generated[:-1]]), d_cache)
                while generated[-1] not in stop and len(generated) < max_tokens:
                    position = len(prompt) + len(generated) - 1   # where generated[-1] goes
                    budget = min(k, max_tokens - len(generated) - 1)
                    started = time.perf_counter()
                    # Bring the draft cache to `position`, then propose `budget` tokens.
                    d_cache.length = min(d_cache.length, position)
                    feed = (prompt + generated)[d_cache.length:position + 1]
                    proposals = []
                    with torch.inference_mode():
                        for _ in range(budget):
                            logits = draft(torch.tensor([feed]), d_cache)
                            proposals.append(int(logits[0, -1].argmax()))
                            if proposals[-1] in stop:
                                break
                            feed = proposals[-1:]
                    stats["draft_ms"] += (time.perf_counter() - started) * 1000
                    started = time.perf_counter()
                    result = ledger.call(position, [generated[-1]] + proposals, verify)
                    stats["verify_ms"] += (time.perf_counter() - started) * 1000
                    if on_step:
                        on_step(result)
                    target = result["tokens"]
                    accepted = 0
                    while accepted < len(proposals) and proposals[accepted] == target[accepted]:
                        accepted += 1
                    stats["rounds"] += 1
                    stats["proposed"] += len(proposals)
                    stats["accepted"] += accepted
                    for token in proposals[:accepted] + [target[accepted]]:
                        generated.append(token)
                        yield token
                        if token in stop or len(generated) >= max_tokens:
                            return
                return
            except (SessionLost, StageUnavailable) as error:
                replays += 1
                self._recover(error, replays, bool(generated))

    def _wait_for_chain(self):
        """Block until every stage answers, or raise StageUnavailable."""
        deadline = time.monotonic() + self.unavailable_seconds
        delay = 0.5
        while True:
            try:
                self.runtime.chain()
                return
            except RouteError as error:
                if error.status != 429:
                    raise StageUnavailable(f"pipeline unavailable: {error}") from error
                raise RateLimited(str(error), error.retry_after or DEFAULT_COOLDOWN_S) from error
            except Exception as error:  # noqa: BLE001
                if time.monotonic() + delay > deadline:
                    raise StageUnavailable(f"pipeline unavailable: {error}") from error
                time.sleep(delay)
                delay = min(delay * 2, 5.0)
