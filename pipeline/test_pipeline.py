import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

import torch

from pipeline import split as splitter
from pipeline.model import ModelConfig, Stage
from pipeline.runtime import Coordinator, StageRuntime, sample
from pipeline.runtime_stage import load_stage
from transport import wire
from transport.client import StageClient, StageError
from transport.server import Config, RouteError, serve

KEY = b"p" * 32
TINY = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 6, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 300, "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "bos_token_id": 1, "eos_token_id": 2}


def tiny_checkpoint(directory, model_type):
    from transformers import AutoConfig, AutoModelForCausalLM
    torch.manual_seed(0)
    config = AutoConfig.for_model(model_type, **TINY, tie_word_embeddings=model_type == "qwen3")
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
    with torch.no_grad():  # random norms and biases so a wrong mapping cannot pass
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.uniform_(0.5, 1.5)
    model.save_pretrained(directory)
    return model


def chained(stages, tokens, caches, logits_for="last"):
    x = tokens
    for stage, cache in zip(stages, caches):
        x = stage(x, cache, logits_for=logits_for)
    return x


class TestSplitAndParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.models = {}
        for model_type in ("llama", "qwen3"):
            source = Path(cls.tmp.name) / model_type
            reference = tiny_checkpoint(source, model_type)
            splitter.split(source, Path(cls.tmp.name) / f"{model_type}-4", 4, balance="layers",
                           model=f"tiny/{model_type}", revision="r1")
            stages = [load_stage(Path(cls.tmp.name) / f"{model_type}-4" / f"stage-{i}")[0] for i in range(4)]
            cls.models[model_type] = (reference, stages)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_four_stages_match_unsharded_transformers(self):
        tokens = torch.randint(3, 300, (1, 23), generator=torch.Generator().manual_seed(1))
        for model_type, (reference, stages) in self.models.items():
            with self.subTest(model_type), torch.inference_mode():
                expected = reference(tokens).logits
                got = chained(stages, tokens, [s.new_cache() for s in stages], logits_for="all")
                torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
                ref_tokens = reference.generate(tokens, max_new_tokens=12, do_sample=False,
                                                eos_token_id=None, pad_token_id=0)[0, 23:].tolist()
                caches, x, out = [s.new_cache() for s in stages], tokens, []
                for _ in range(12):
                    token = int(chained(stages, x, caches)[0, -1].argmax())
                    out.append(token)
                    x = torch.tensor([[token]])
                self.assertEqual(out, ref_tokens)

    def test_chunked_prefill_matches_single_prefill(self):
        _, stages = self.models["qwen3"]
        tokens = torch.randint(3, 300, (1, 20), generator=torch.Generator().manual_seed(2))
        whole = chained(stages, tokens, [s.new_cache() for s in stages])
        caches = [s.new_cache() for s in stages]
        for start in range(0, 20, 6):
            part = chained(stages, tokens[:, start:start + 6], caches)
        torch.testing.assert_close(part, whole, rtol=1e-5, atol=1e-5)

    def test_stage_files_hold_only_their_tensors(self):
        root = Path(self.tmp.name) / "llama-4"
        from safetensors import safe_open
        for index in range(4):
            with safe_open(root / f"stage-{index}" / "model.safetensors", "pt") as handle:
                names = set(handle.keys())
            self.assertEqual("embed_tokens.weight" in names, index == 0)
            self.assertEqual("lm_head.weight" in names, index == 3)
        manifest = (root / "stage-1" / "model.safetensors").read_bytes()
        (root / "stage-1" / "tampered").write_bytes(manifest)
        with self.assertRaisesRegex(ValueError, "digest"):
            bad = root / "stage-x"
            bad.mkdir(exist_ok=True)
            (bad / "stage.json").write_text((root / "stage-1" / "stage.json").read_text())
            (bad / "model.safetensors").write_bytes(manifest[:-1] + b"\0")
            load_stage(bad)


class TestPartition(unittest.TestCase):
    def test_minimizes_the_largest_stage(self):
        costs = [1, 1, 1, 1, 1, 1, 1, 1]
        self.assertEqual(splitter.partition(costs, 4), [(0, 2), (2, 4), (4, 6), (6, 8)])
        ranges = splitter.partition(costs, 4, first_extra=0, last_extra=3)
        worst = max(e - s + (3 if e == 8 else 0) for s, e in ranges)
        self.assertEqual(worst, 4)  # 1 layer + head of cost 3 is the floor
        self.assertEqual(ranges[-1], (7, 8))


class TestSampling(unittest.TestCase):
    def test_greedy_and_seeded_sampling_are_repeatable(self):
        logits = torch.randn(1, 50, generator=torch.Generator().manual_seed(3))
        self.assertEqual(sample(logits, {}, 5).item(), logits.argmax().item())
        options = {"temperature": 0.8, "top_p": 0.9, "seed": 7}
        self.assertEqual(sample(logits, options, 5).item(), sample(logits, options, 5).item())


class TestPipelineOverHttp(unittest.TestCase):
    """Stage 0 in process; stages 1-3 as signed HTTP services on loopback."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        source = Path(cls.tmp.name) / "qwen3"
        tiny_checkpoint(source, "qwen3")
        root = Path(cls.tmp.name) / "stages"
        splitter.split(source, root, 4, balance="layers", model="tiny/qwen3", revision="r1")
        cls.servers, cls.runtimes = [], {}
        next_url = None
        for index in (3, 2, 1):
            stage, manifest = load_stage(root / f"stage-{index}")
            runtime = StageRuntime(stage, manifest, next_url=next_url, next_key=KEY, max_sessions=4)
            server = serve(Config(KEY, name=f"s{index}"), "127.0.0.1", 0, routes=runtime.routes())
            threading.Thread(target=server.serve_forever, daemon=True).start()
            cls.servers.append(server)
            cls.runtimes[index] = runtime
            next_url = f"http://127.0.0.1:{server.server_address[1]}"
        stage, manifest = load_stage(root / "stage-0")
        cls.runtimes[0] = StageRuntime(stage, manifest, next_url=next_url, next_key=KEY)
        cls.stage1_url = next_url
        cls.local = [load_stage(root / f"stage-{i}")[0] for i in range(4)]

    @classmethod
    def tearDownClass(cls):
        for server in cls.servers:
            server.shutdown()
            server.server_close()
        cls.tmp.cleanup()

    def expected(self, prompt, count):
        caches, x, out = [s.new_cache() for s in self.local], torch.tensor([prompt]), []
        for _ in range(count):
            token = int(chained(self.local, x, caches)[0, -1].argmax())
            out.append(token)
            x = torch.tensor([[token]])
        return out

    def test_generation_matches_in_process_stages(self):
        prompt = list(range(5, 40))
        coordinator = Coordinator(self.runtimes[0], prefill_chunk=16)
        steps = []
        got = list(coordinator.generate(prompt, 15, on_step=steps.append))
        self.assertEqual(got, self.expected(prompt, 15))
        self.assertEqual([t["stage"] for t in steps[-1]["timings"]], [0, 1, 2, 3])
        chain = self.runtimes[0].chain()
        self.assertEqual([entry["stage"] for entry in chain], [0, 1, 2, 3])

    def test_speculative_decoding_equals_greedy(self):
        prompt = list(range(7, 31))
        expected = self.expected(prompt, 20)
        coordinator = Coordinator(self.runtimes[0], prefill_chunk=16)
        # A perfect draft (the target itself) and a poor draft (other weights).
        perfect = Stage(self.local[0].c, 0, self.local[0].c.layers)
        state = {}
        for index, stage in enumerate(self.local):
            for name, value in stage.state_dict().items():
                if name.startswith("layers."):
                    layer, rest = name.split(".", 2)[1:]
                    name = f"layers.{int(layer) + stage.start}.{rest}"
                state[name] = value
        perfect.load_state_dict(state)
        poor = Stage(self.local[0].c, 0, self.local[0].c.layers)
        for draft, label in ((perfect, "perfect"), (poor, "poor")):
            stats = {}
            got = list(coordinator.speculate(prompt, 20, draft.eval(), k=4, stats=stats))
            self.assertEqual(got, expected, label)
            if label == "perfect":
                self.assertEqual(stats["accepted"], stats["proposed"])

    def test_lost_session_is_replayed_with_identical_output(self):
        prompt = list(range(50, 70))
        coordinator = Coordinator(self.runtimes[0], prefill_chunk=8)
        evicted = []

        def on_step(result):
            if len(evicted) == 0 and len(on_step.seen) == 5:
                self.runtimes[2].sessions.clear()  # as if stage 2 restarted
                evicted.append(True)
            on_step.seen.append(result)
        on_step.seen = []
        got = list(coordinator.generate(prompt, 12, on_step=on_step))
        self.assertEqual(got, self.expected(prompt, 12))
        self.assertEqual(coordinator.replays, 1)

    def record_calls(self, index):
        """Wrap stage `index`'s step to record (position, token count) per call."""
        runtime, calls = self.runtimes[index], []
        original = runtime.step

        def step(session, position, x, options):
            calls.append((position, int(x.shape[1])))
            return original(session, position, x, options)
        runtime.step = step
        self.addCleanup(lambda: delattr(runtime, "step"))
        return calls

    def evict_after(self, steps, index=2):
        def on_step(result):
            if len(on_step.seen) == steps:
                self.runtimes[index].sessions.clear()  # as if the stage restarted
            on_step.seen.append(result)
        on_step.seen = []
        return on_step

    def test_replay_preserves_prefill_and_decode_boundaries(self):
        prompt = list(range(50, 70))
        coordinator = Coordinator(self.runtimes[0], prefill_chunk=8)
        calls = self.record_calls(1)
        got = list(coordinator.generate(prompt, 12, on_step=self.evict_after(5)))
        self.assertEqual(got, self.expected(prompt, 12))
        original = [(0, 8), (8, 8), (16, 4)] + [(20 + i, 1) for i in range(11)]
        # Stage 2 loses the session after the sixth result, so the call at position 25 fails.
        # The replay repeats the 8 + 8 + 4 prefill and the five 1-token decode calls exactly.
        lost_at = original.index((25, 1))
        self.assertEqual(calls, original[:lost_at + 1] + original[:lost_at] + original[lost_at:])

    def test_replay_is_exact_with_a_shape_dependent_stage(self):
        """Emulates the int8 kernel switch: a stage whose output depends on the batch's row count.

        With int8w weights, a replay that resent generated tokens as one prefill batch
        changed greedy output on Qwen3-0.6B (2 of 8 prompts). The tiny random model here
        repeats one token whatever the context, so this compares what the replay must
        restore: the last stage's keys and values, which must equal the uninterrupted run's.
        """
        runtime = self.runtimes[1]
        original = runtime.stage.forward

        def forward(x, cache, logits_for="last"):
            out = original(x, cache, logits_for=logits_for)
            return -out if x.shape[1] > 1 else out  # very different numerics for multi-row batches
        runtime.stage.forward = forward
        self.addCleanup(lambda: delattr(runtime.stage, "forward"))
        prompt = list(range(80, 100))
        coordinator = Coordinator(self.runtimes[0], prefill_chunk=8)
        last = self.runtimes[3]
        reference = list(coordinator.generate(prompt, 16))
        ref_cache = next(reversed(last.sessions.values()))
        for steps in (1, 4, 9):
            got = list(coordinator.generate(prompt, 16, on_step=self.evict_after(steps)))
            self.assertEqual(got, reference, f"evicted after {steps} steps")
            cache = next(reversed(last.sessions.values()))
            self.assertEqual(cache.length, ref_cache.length)
            for layer in range(len(cache.k)):
                n = cache.length
                self.assertTrue(torch.equal(cache.k[layer][:, :, :n], ref_cache.k[layer][:, :, :n]),
                                f"keys differ after a replay at step {steps}, layer {layer}")
                self.assertTrue(torch.equal(cache.v[layer][:, :, :n], ref_cache.v[layer][:, :, :n]))

    def test_speculative_replay_repeats_verify_batches(self):
        prompt = list(range(7, 31))
        expected = self.expected(prompt, 20)
        coordinator = Coordinator(self.runtimes[0], prefill_chunk=16)
        draft = Stage(self.local[0].c, 0, self.local[0].c.layers).eval()  # poor draft: random weights
        calls = self.record_calls(1)
        got = list(coordinator.speculate(prompt, 20, draft, k=3, on_step=self.evict_after(3)))
        self.assertEqual(got, expected)
        first = calls.index((0, 16), 1)  # the replay starts again at position 0
        self.assertEqual(calls[first:first + first - 1], calls[:first - 1])

    def test_replay_mismatch_is_an_error_not_silent_divergence(self):
        from pipeline.runtime import Ledger, ReplayMismatch
        coordinator = Coordinator(self.runtimes[0], prefill_chunk=8)
        ledger = Ledger(coordinator, "mismatch")
        ledger.call(0, list(range(10, 18)), {})
        ledger.calls[0] = ledger.calls[0][:3] + ([299],)
        with self.assertRaises(ReplayMismatch):
            ledger.replay()

    def test_bf16_stage_accepts_f32_and_bf16_activations(self):
        from pipeline.runtime import to_bytes
        stage, manifest = load_stage(Path(self.tmp.name) / "stages" / "stage-3", dtype="bf16")
        runtime = StageRuntime(stage, manifest)
        for wire_dtype, torch_dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
            hidden = torch.randn(1, 3, 64).to(torch_dtype)
            frame = wire.encode(to_bytes(hidden), wire_dtype, [1, 3, 64], revision="r1", session=wire_dtype,
                                position=0, stage=3)
            result, _ = runtime.forward_route(*wire.decode(frame))
            self.assertEqual(len(wire.decode(result)[0]["options"]["tokens"]), 1)

    def test_stages_reject_wrong_revision_stage_and_position(self):
        client = StageClient(self.stage1_url, KEY, use_env_proxy=False)
        hidden = torch.zeros(1, 1, 64).numpy().tobytes()
        cases = [dict(revision="other", session="s", position=0, stage=1),
                 dict(revision="r1", session="s", position=0, stage=2),
                 dict(revision="r1", session="missing", position=3, stage=1)]
        for context in cases:
            with self.assertRaises(StageError) as raised:
                client.forward(wire.encode(hidden, "f32", [1, 1, 64], **context))
            self.assertEqual(raised.exception.status, 409)
        with self.assertRaises(StageError) as raised:
            StageClient(self.stage1_url, b"w" * 32, use_env_proxy=False).forward(
                wire.encode(hidden, "f32", [1, 1, 64], **cases[0]))
        self.assertEqual(raised.exception.status, 401)


class FakeTokenizer:
    eos_token_id, pad_token_id, unk_token_id = 2, None, 0

    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": [5, 6, 7]}

    def convert_tokens_to_ids(self, token):
        return 0

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(f"t{t} " for t in tokens)


class StubCoordinator:
    """Yields `tokens`, then raises `error` if given. Records which path served the request."""

    def __init__(self, tokens, error=None):
        self.tokens, self.error, self.calls, self.replays = tokens, error, [], 0

    def _run(self, on_step):
        for token in self.tokens:
            on_step({"tokens": [token], "timings": []})
            yield token
        if self.error:
            raise self.error

    def generate(self, prompt, max_tokens, options, stop=(), on_step=None):
        self.calls.append("generate")
        return self._run(on_step)

    def speculate(self, prompt, max_tokens, draft, k=4, stop=(), on_step=None, stats=None):
        self.calls.append("speculate")
        stats.update(rounds=0, proposed=0, accepted=0)
        return self._run(on_step)


class TestChatApiFailures(unittest.TestCase):
    """HTTP behaviour of /v1/chat/completions when the pipeline fails."""

    def serve(self, coordinator, draft=None, spec_default=False):
        from pipeline.serve import Api, ApiServer
        api = Api(coordinator, FakeTokenizer(), "cpu-mesh", "k" * 24, 4)
        api.draft, api.spec_default = draft, spec_default
        server = ApiServer(("127.0.0.1", 0), api)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"

    def post(self, url, **body):
        import urllib.error
        import urllib.request
        body = {"model": "cpu-mesh", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, **body}
        request = urllib.request.Request(url, json.dumps(body).encode(),
                                         {"Authorization": "Bearer " + "k" * 24, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.headers, response.read().decode()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.headers, error.read().decode()

    def test_failure_before_first_token_is_an_http_error(self):
        from pipeline.runtime import ReplayMismatch, StageUnavailable
        for error, status, kind in ((StageUnavailable("stage 2 down"), 503, "pipeline_unavailable"),
                                    (ReplayMismatch("tokens differ"), 502, "pipeline_inconsistent"),
                                    (RuntimeError("boom"), 502, "pipeline_error")):
            url = self.serve(StubCoordinator([], error))
            for stream in (True, False):
                code, headers, text = self.post(url, stream=stream)
                self.assertEqual(code, status, (kind, stream))
                self.assertEqual(headers.get_content_type(), "application/json")
                self.assertEqual(json.loads(text)["error"]["type"], kind)
                if status == 503:
                    self.assertEqual(headers.get("Retry-After"), "30")

    def test_failure_after_first_token_ends_the_stream_without_done(self):
        from pipeline.runtime import StageUnavailable
        url = self.serve(StubCoordinator([11, 12], StageUnavailable("stage 3 down")))
        code, _, text = self.post(url, stream=True)
        self.assertEqual(code, 200)
        events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        self.assertIn("t11", text)
        self.assertEqual(json.loads(events[-1])["error"]["type"], "pipeline_unavailable")
        self.assertNotIn("[DONE]", events)

    def test_real_chain_with_a_dead_stage_returns_503(self):
        import socket
        with socket.socket() as probe:  # a port with nothing listening
            probe.bind(("127.0.0.1", 0))
            dead = f"http://127.0.0.1:{probe.getsockname()[1]}"
        with tempfile.TemporaryDirectory() as tmp:
            tiny_checkpoint(Path(tmp) / "m", "qwen3")
            splitter.split(Path(tmp) / "m", Path(tmp) / "s", 2, balance="layers", model="tiny/qwen3", revision="r1")
            stage, manifest = load_stage(Path(tmp) / "s" / "stage-0")
        runtime = StageRuntime(stage, manifest, next_url=dead, next_key=KEY)
        url = self.serve(Coordinator(runtime, unavailable_seconds=1.0))
        for stream in (True, False):
            code, _, text = self.post(url, stream=stream)
            self.assertEqual(code, 503)
            self.assertEqual(json.loads(text)["error"]["type"], "pipeline_unavailable")

    def test_speculative_decoding_is_opt_in(self):
        coordinator = StubCoordinator([11, 2])
        url = self.serve(coordinator, draft=object())
        self.post(url)
        self.post(url, cpu_shard={"speculative": True})
        self.assertEqual(coordinator.calls, ["generate", "speculate"])
        coordinator = StubCoordinator([11, 2])
        self.post(self.serve(coordinator, draft=object(), spec_default=True))
        self.assertEqual(coordinator.calls, ["speculate"])


@unittest.skipUnless(os.environ.get("CPU_SHARD_QWEN3_06B_STAGES"), "set CPU_SHARD_QWEN3_06B_STAGES to split Qwen3-0.6B stages")
class TestInt8ReplayOnQwen3(unittest.TestCase):
    """The original failure: int8w Qwen3-0.6B, stage 2 loses its state after 40 tokens."""

    def test_replay_matches_uninterrupted_greedy_output(self):
        from transformers import AutoTokenizer
        root = Path(os.environ["CPU_SHARD_QWEN3_06B_STAGES"])
        runtimes, next_url, servers = {}, None, []
        for index in (3, 2, 1, 0):
            stage, manifest = load_stage(root / f"stage-{index}", dtype="f32", quant="int8w")
            runtimes[index] = StageRuntime(stage, manifest, next_url=next_url, next_key=KEY)
            if index:
                server = serve(Config(KEY), "127.0.0.1", 0, routes=runtimes[index].routes())
                threading.Thread(target=server.serve_forever, daemon=True).start()
                servers.append(server)
                next_url = f"http://127.0.0.1:{server.server_address[1]}"
        self.addCleanup(lambda: [s.shutdown() for s in servers])
        tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
        prompts = json.loads((Path(__file__).with_name("prompts.json")).read_text())
        for prompt in prompts:
            ids = tokenizer.apply_chat_template(prompt["messages"], add_generation_prompt=True,
                                                return_dict=True)["input_ids"]
            coordinator = Coordinator(runtimes[0])
            reference = list(coordinator.generate(ids, 64))

            def on_step(result, seen=[]):
                if len(seen) == 40:
                    runtimes[2].sessions.clear()
                seen.append(result)
            self.assertEqual(list(coordinator.generate(ids, 64, on_step=on_step)), reference, prompt["id"])
            self.assertEqual(coordinator.replays, 1)


if __name__ == "__main__":
    unittest.main()
