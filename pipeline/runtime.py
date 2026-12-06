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


class StageRuntime:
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

    def chain_route(self, header, payload):
        mine = {"stage": self.index, "instance": self.instance, "revision": self.revision,
                "layers": [self.manifest["start"], self.manifest["end"]], "settings": self.settings,
                "memory": process_memory()}
        chain = [mine]
        if self.next:
            downstream, _, _ = self.client().chain(wire.encode(b"", "u8", [0], stage=self.index + 1))
            chain += downstream["options"]["chain"]
        return wire.encode(b"", "u8", [0], options={"chain": chain}), {}

    # Compute -----------------------------------------------------------

    def step(self, session, position, x, options):
        """Run this stage and everything after it. Returns wire.encode arguments."""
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

    def chain(self):
        """Instance, revision, and layers of this stage and every stage after it."""
        return wire.decode(self.chain_route({}, b"")[0])[0]["options"]["chain"]


class SessionLost(RuntimeError):
    pass


class StageUnavailable(RuntimeError):
    pass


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
            if error.status in (502, 504):
                raise StageUnavailable(str(error)) from error
            raise
        result = context["options"]
        if dtype == "f32":
            result["logits"] = from_bytes(payload, dtype, shape)
        return result

    def _prefill(self, session, tokens, options):
        result, position, chunks = None, 0, []
        for start in range(0, len(tokens), self.prefill_chunk):
            chunk = tokens[start:start + self.prefill_chunk]
            result = self._call(session, position, chunk, options)
            chunks.append(result.get("timings", []))
            position += len(chunk)
        if result is not None:
            result["prefill_chunks"] = chunks
        return result

    def generate(self, prompt, max_tokens, options=None, stop=(), on_step=None):
        """Yield generated token IDs. on_step(result) receives per-step timings."""
        options = dict(options or {})
        session = uuid.uuid4().hex
        generated, replays = [], 0
        while True:
            try:
                if not generated:
                    result = self._prefill(session, prompt, options)
                else:
                    # Replay after state loss: rebuild every stage's cache.
                    result = self._prefill(session, prompt + generated[:-1], options)
                    result = self._call(session, len(prompt) + len(generated) - 1, generated[-1:], options)
                while True:
                    if on_step:
                        on_step(result)
                    token = result["tokens"][0]
                    generated.append(token)
                    yield token
                    if token in stop or len(generated) >= max_tokens:
                        return
                    position = len(prompt) + len(generated) - 1
                    result = self._call(session, position, [token], options)
            except (SessionLost, StageUnavailable) as error:
                replays += 1
                self.replays += 1
                if replays > self.max_replays:
                    raise
                if isinstance(error, StageUnavailable):
                    self._wait_for_chain()

    def speculate(self, prompt, max_tokens, draft, k=4, stop=(), on_step=None, stats=None):
        """Greedy speculative decoding with a local draft model. Yields token IDs.

        The draft proposes k tokens; one pipeline pass scores the last accepted
        token plus the k proposals and returns the target's greedy token after
        each. The longest agreeing prefix is kept, plus the target's own next
        token, so the output equals plain greedy decoding of the target.
        Rejected positions are dropped by rewinding every stage's cache.
        """
        stats = stats if stats is not None else {}
        stats.update(rounds=0, proposed=0, accepted=0, draft_ms=0.0, verify_ms=0.0)
        session = uuid.uuid4().hex
        verify = {"all_tokens": True, "rewind": True}
        generated, replays = [], 0
        while True:
            try:
                if not generated:
                    result = self._prefill(session, prompt, {})
                    if on_step:
                        on_step(result)
                    generated.append(result["tokens"][0])
                    yield generated[-1]
                else:  # replay after state loss
                    self._prefill(session, prompt + generated[:-1], {})
                d_cache, d_len = draft.new_cache(), 0
                with torch.inference_mode():
                    draft(torch.tensor([prompt + generated[:-1]]), d_cache)
                d_len = len(prompt) + len(generated) - 1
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
                    result = self._call(session, position, [generated[-1]] + proposals, verify)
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
                self.replays += 1
                if replays > self.max_replays:
                    raise
                if isinstance(error, StageUnavailable):
                    self._wait_for_chain()

    def _wait_for_chain(self):
        """Block until every stage answers, or raise StageUnavailable."""
        deadline = time.monotonic() + self.unavailable_seconds
        delay = 0.5
        while True:
            try:
                self.runtime.chain()
                return
            except Exception as error:  # noqa: BLE001
                if time.monotonic() + delay > deadline:
                    raise StageUnavailable(f"pipeline unavailable: {error}") from error
                time.sleep(delay)
                delay = min(delay * 2, 5.0)
