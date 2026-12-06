import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import torch

from pipeline import split as splitter
from pipeline.model import ModelConfig, Stage
from pipeline.runtime import Coordinator, StageRuntime, sample, verify_chain
from pipeline.runtime_stage import load_stage
from transport import wire
from transport.client import StageClient, StageError
from transport.server import Config, RouteError, serve

KEY = b"p" * 32
TINY = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 6, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 300, "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "bos_token_id": 1, "eos_token_id": 2}


def tiny_checkpoint(directory, model_type, initializer_range=0.02):
    from transformers import AutoConfig, AutoModelForCausalLM
    torch.manual_seed(0)
    config = AutoConfig.for_model(model_type, **TINY, tie_word_embeddings=model_type == "qwen3",
                                  initializer_range=initializer_range)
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


MOE = {**TINY, "moe_intermediate_size": 32, "num_experts": 8, "num_experts_per_tok": 2, "norm_topk_prob": True,
       "mlp_only_layers": [1], "decoder_sparse_step": 1, "initializer_range": 0.2}


class TestMixtureOfExperts(unittest.TestCase):
    """Qwen3-MoE stages: routed experts, a dense layer in between, and int8w with an fp router."""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoConfig, AutoModelForCausalLM
        cls.tmp = tempfile.TemporaryDirectory()
        torch.manual_seed(0)
        config = AutoConfig.for_model("qwen3_moe", **MOE, tie_word_embeddings=False)
        cls.reference = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
        cls.source = Path(cls.tmp.name) / "moe"
        cls.reference.save_pretrained(cls.source)
        splitter.split(cls.source, Path(cls.tmp.name) / "s", 4, balance="layers", model="tiny/moe", revision=SHA)
        cls.stages = [load_stage(Path(cls.tmp.name) / "s" / f"stage-{i}")[0] for i in range(4)]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_four_moe_stages_match_unsharded_transformers(self):
        from pipeline.model import MLP, SparseMoE
        kinds = [type(layer.mlp) for stage in self.stages for layer in stage.layers]
        self.assertEqual(kinds, [SparseMoE, MLP, SparseMoE, SparseMoE, SparseMoE, SparseMoE])
        tokens = torch.randint(3, 300, (1, 23), generator=torch.Generator().manual_seed(1))
        with torch.inference_mode():
            expected = self.reference(tokens).logits
            got = chained(self.stages, tokens, [s.new_cache() for s in self.stages], logits_for="all")
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
            reference = self.reference.generate(tokens, max_new_tokens=16, do_sample=False, eos_token_id=None,
                                                pad_token_id=0)[0, 23:].tolist()
            caches, x, out = [s.new_cache() for s in self.stages], tokens, []
            for _ in range(16):  # one-token decode steps take the ungrouped expert path
                token = int(chained(self.stages, x, caches)[0, -1].argmax())
                out.append(token)
                x = torch.tensor([[token]])
        self.assertEqual(out, reference)
        self.assertGreater(len(set(out)), 4)

    def test_int8w_keeps_the_router_in_full_precision(self):
        from pipeline.quant import Int8WeightLinear
        from pipeline.runtime_stage import load_from_dir
        stage, manifest = load_from_dir(self.source, "0-2,2-4,4-6", 1, quant="int8w")
        moe = stage.layers[0].mlp
        self.assertIsInstance(moe.gate, torch.nn.Linear)
        self.assertIsInstance(moe.experts[0].down_proj, Int8WeightLinear)
        self.assertEqual(manifest["revision"], "local:0-2,2-4,4-6")


class TestBoundedLoading(unittest.TestCase):
    """Stages are assembled one module at a time, and quantized as they are read."""

    def test_reads_one_module_at_a_time_and_quantizes_before_the_next(self):
        from pipeline.model import tensor_names
        from pipeline.quant import Int8WeightLinear
        from pipeline.runtime_stage import assemble
        from safetensors import safe_open
        with tempfile.TemporaryDirectory() as tmp:
            tiny_checkpoint(Path(tmp) / "m", "qwen3")
            config = ModelConfig.load(Path(tmp) / "m" / "config.json")
            names = tensor_names(config, 4, 6)
            reads, stage_box = [], []

            def read(stored):
                if stage_box:  # every layer read so far is already int8
                    raw = [m for m in stage_box[0].modules() if type(m) is torch.nn.Linear
                           and m.weight.device.type != "meta"]
                    self.assertEqual(raw, [])
                reads.append(sorted(stored))
                with safe_open(Path(tmp) / "m" / "model.safetensors", "pt") as handle:
                    return {name: handle.get_tensor(name) for name in stored}

            import pipeline.runtime_stage as rs
            original = rs.Stage

            def capture(*args):
                stage_box.append(original(*args))
                return stage_box[0]
            rs.Stage = capture
            try:
                stage = assemble(config, 4, 6, names, read, quant="int8w")
            finally:
                rs.Stage = original
        self.assertEqual(len(reads), 4)  # layer 4, layer 5, final norm, head (tied to the embedding)
        self.assertTrue(all(n.startswith("model.layers.4.") for n in reads[0]))
        self.assertTrue(all(n.startswith("model.layers.5.") for n in reads[1]))
        self.assertEqual(reads[2:], [["model.norm.weight"], ["model.embed_tokens.weight"]])
        self.assertIsInstance(stage.lm_head, Int8WeightLinear)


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


SHA = "0123456789abcdef0123456789abcdef01234567"


def stage_info(index, start, end, stages=4, layers=8, revision=SHA, model="tiny/qwen3"):
    return {"stage": index, "stages": stages, "model": model, "revision": revision,
            "layers": [start, end], "total_layers": layers}


GOOD_CHAIN = [stage_info(0, 0, 2), stage_info(1, 2, 4), stage_info(2, 4, 6), stage_info(3, 6, 8)]


class StubRuntime:
    """Answers chain probes with a fixed list, or raises `error`."""

    def __init__(self, chain=None, error=None):
        self.chain_result, self.error, self.probes = list(GOOD_CHAIN if chain is None else chain), error, 0

    def chain(self, budget_s=None):
        self.probes += 1
        if self.error:
            raise self.error
        return self.chain_result


class StubCoordinator:
    """Yields `tokens`, then raises `error` if given. Records which path served the request."""

    def __init__(self, tokens, error=None, runtime=None):
        self.tokens, self.error, self.calls, self.replays = tokens, error, [], 0
        self.runtime = runtime or StubRuntime()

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


class TestInt8ReplayTokens(unittest.TestCase):
    """CI version of the int8w replay failure, on real int8 weights and real tokens.

    Wider initial weights make the tiny model's greedy output vary, and a kernel
    threshold of 4 rows puts decode calls on the packed int8 kernel and 8-token
    prefill chunks on dequantize + GEMM, as long prefills are on Qwen3. Before
    exact replay, resent tokens took the other path and resumed output diverged.
    """

    @classmethod
    def setUpClass(cls):
        from pipeline import quant
        cls.saved_rows, quant.INT8_KERNEL_ROWS = quant.INT8_KERNEL_ROWS, 4
        cls.tmp = tempfile.TemporaryDirectory()
        source, root = Path(cls.tmp.name) / "qwen3", Path(cls.tmp.name) / "stages"
        tiny_checkpoint(source, "qwen3", initializer_range=0.2)
        splitter.split(source, root, 4, balance="layers", model="tiny/qwen3", revision=SHA)
        cls.servers, cls.runtimes, next_url = [], {}, None
        for index in (3, 2, 1, 0):
            stage, manifest = load_stage(root / f"stage-{index}", quant="int8w")
            cls.runtimes[index] = StageRuntime(stage, manifest, next_url=next_url, next_key=KEY, max_sessions=4)
            if index:
                server = serve(Config(KEY, name=f"s{index}"), "127.0.0.1", 0, routes=cls.runtimes[index].routes())
                threading.Thread(target=server.serve_forever, daemon=True).start()
                cls.servers.append(server)
                next_url = f"http://127.0.0.1:{server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        from pipeline import quant
        quant.INT8_KERNEL_ROWS = cls.saved_rows
        for server in cls.servers:
            server.shutdown()
            server.server_close()
        cls.tmp.cleanup()

    def test_resumed_tokens_equal_an_uninterrupted_run(self):
        coordinator = Coordinator(self.runtimes[0], prefill_chunk=8)
        varied = 0
        for seed in range(6):
            prompt = torch.randint(3, 300, (20,), generator=torch.Generator().manual_seed(seed)).tolist()
            reference = list(coordinator.generate(prompt, 32))
            varied += len(set(reference)) > 8
            for index, steps in ((2, 12), (3, 20)):
                def on_step(result, index=index, steps=steps):
                    if len(on_step.seen) == steps:
                        self.runtimes[index].sessions.clear()  # stage `index` restarts mid-generation
                    on_step.seen.append(result)
                on_step.seen = []
                before = coordinator.replays
                got = list(coordinator.generate(prompt, 32, on_step=on_step))
                self.assertEqual(coordinator.replays, before + 1)
                self.assertEqual(got, reference, f"prompt {seed}, stage {index} lost after {steps} steps")
        self.assertGreaterEqual(varied, 4, "the fixture must produce varied tokens to be a meaningful check")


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


class TestDownstreamRateLimit(unittest.TestCase):
    """A 429 from the ingress between stages 1 and 2, reproduced with transport.fake_ingress.

    Stage 0 serves the API in process; stages 1-3 are signed HTTP services, and stage 1
    reaches stage 2 through the fake ingress, which answers HTML 429 pages with Retry-After.
    """

    @classmethod
    def setUpClass(cls):
        from pipeline.serve import Api, ApiServer
        from transport.fake_ingress import Ingress
        cls.tmp = tempfile.TemporaryDirectory()
        source, root = Path(cls.tmp.name) / "m", Path(cls.tmp.name) / "s"
        tiny_checkpoint(source, "qwen3")
        splitter.split(source, root, 4, balance="layers", model="tiny/qwen3", revision=SHA)
        cls.servers, cls.runtimes, next_url = [], {}, None
        for index in (3, 2, 1):
            stage, manifest = load_stage(root / f"stage-{index}")
            runtime = StageRuntime(stage, manifest, next_url=next_url, next_key=KEY)
            server = serve(Config(KEY, name=f"s{index}"), "127.0.0.1", 0, routes=runtime.routes())
            threading.Thread(target=server.serve_forever, daemon=True).start()
            cls.servers.append(server)
            cls.runtimes[index] = runtime
            next_url = f"http://127.0.0.1:{server.server_address[1]}"
            if index == 2:
                cls.ingress = Ingress(("127.0.0.1", 0), next_url, cooldown=3)
                threading.Thread(target=cls.ingress.serve_forever, daemon=True).start()
                cls.servers.append(cls.ingress)
                next_url = f"http://127.0.0.1:{cls.ingress.server_address[1]}"
        stage, manifest = load_stage(root / "stage-0")
        cls.runtimes[0] = StageRuntime(stage, manifest, next_url=next_url, next_key=KEY)
        cls.api = Api(Coordinator(cls.runtimes[0], unavailable_seconds=30.0), FakeTokenizer(), "cpu-mesh",
                      "k" * 24, 4)
        api_server = ApiServer(("127.0.0.1", 0), cls.api)
        threading.Thread(target=api_server.serve_forever, daemon=True).start()
        cls.servers.append(api_server)
        cls.url = f"http://127.0.0.1:{api_server.server_address[1]}/v1/chat/completions"

    @classmethod
    def tearDownClass(cls):
        for server in cls.servers:
            server.shutdown()
            server.server_close()
        cls.tmp.cleanup()

    def setUp(self):
        self.clear()

    def clear(self):
        with self.ingress.lock:
            self.ingress.limited_until, self.ingress.allow = 0.0, None
        for runtime in self.runtimes.values():
            runtime.cooldown_until = 0.0
        self.api.mark_unavailable()

    post = TestChatApiFailures.post

    def test_429_before_streaming_is_a_503_with_the_cooldown(self):
        self.ingress.limit_now(3)
        rejected = self.ingress.rejected
        for stream in (True, False):
            started = time.monotonic()
            code, headers, text = self.post(self.url, stream=stream)
            self.assertLess(time.monotonic() - started, 2.0)  # no replay, no wait for the chain
            self.assertEqual(code, 503)
            self.assertEqual(headers.get_content_type(), "application/json")
            self.assertEqual(json.loads(text)["error"]["type"], "pipeline_unavailable")
            self.assertIn("rate-limited", json.loads(text)["error"]["message"])
            self.assertIn(int(headers["Retry-After"]), (1, 2, 3))
        # One request reached the ingress (the first readiness probe); every later call was held back.
        self.assertEqual(self.ingress.rejected, rejected + 1)
        self.assertGreater(self.runtimes[1].cooldown_remaining(), 0)
        self.assertGreater(self.runtimes[0].cooldown_remaining(), 0)
        suppressed = self.runtimes[0].suppressed
        self.api.mark_unavailable()
        self.assertFalse(self.api.readiness()[0])  # a fresh probe stops at stage 0's own cooldown
        self.assertEqual(self.runtimes[0].suppressed, suppressed + 1)
        try:  # /health reports the same cooldown without probing
            urllib.request.urlopen(self.url.replace("/v1/chat/completions", "/health"), timeout=5)
            self.fail("health should be 503 during the cooldown")
        except urllib.error.HTTPError as error:
            self.assertEqual(error.code, 503)
            self.assertIn(int(error.headers["Retry-After"]), (1, 2, 3))
        self.assertEqual(self.ingress.rejected, rejected + 1)

    def test_service_returns_after_the_cooldown(self):
        self.ingress.limit_now(1)
        code, _, _ = self.post(self.url)
        self.assertEqual(code, 503)
        deadline = time.monotonic() + 5
        while self.runtimes[0].cooldown_remaining() > 0 and time.monotonic() < deadline:
            time.sleep(0.1)
        self.api.mark_unavailable()
        code, _, text = self.post(self.url)
        self.assertEqual(code, 200, text)
        body = json.loads(text)
        steps = body["usage"]["completion_tokens"] + (body["choices"][0]["finish_reason"] == "stop")
        self.assertGreater(steps, 0)
        self.assertEqual(body["cpu_shard"]["inter_stage_calls"], 3 * steps)  # 1 prefill chunk, 3 boundaries

    def test_429_after_streaming_starts_ends_with_an_error_event(self):
        self.assertTrue(self.api.readiness()[0])  # cached; the request itself makes no probe
        # Let prefill and two decode steps through, then rate-limit.
        with self.ingress.lock:
            self.ingress.allow = self.ingress.forwarded + 3
        started = time.monotonic()
        code, _, text = self.post(self.url, stream=True, max_tokens=12)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(code, 200)
        events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        error = json.loads(events[-1])["error"]
        self.assertEqual(error["type"], "pipeline_unavailable")
        self.assertEqual(error["code"], "upstream_rate_limited")
        self.assertGreaterEqual(error["retry_after"], 1)
        self.assertNotIn("[DONE]", events)
        self.assertGreaterEqual(sum('"content": "t' in e for e in events), 3)

    def test_429_without_retry_after_uses_the_default_cooldown(self):
        from pipeline.runtime import DEFAULT_COOLDOWN_S
        self.ingress.send_retry_after = False
        self.addCleanup(setattr, self.ingress, "send_retry_after", True)
        self.ingress.limit_now(1)
        code, headers, _ = self.post(self.url)
        self.assertEqual(code, 503)
        self.assertGreater(int(headers["Retry-After"]), DEFAULT_COOLDOWN_S - 2)


class TestQualityDecodePath(unittest.TestCase):
    def test_decode_path_matches_one_batch_in_fp32(self):
        from pipeline.quality import forward_window
        with tempfile.TemporaryDirectory() as tmp:
            tiny_checkpoint(Path(tmp) / "m", "qwen3")
            splitter.split(Path(tmp) / "m", Path(tmp) / "s", 2, balance="layers", model="tiny/qwen3", revision="r1")
            stages = [load_stage(Path(tmp) / "s" / f"stage-{i}")[0] for i in range(2)]
        window = torch.arange(3, 23)
        with torch.inference_mode():
            for prefill in (0, 7):
                x_batch, x_decode = window, window
                for stage in stages:
                    x_batch = forward_window(stage, x_batch, "prefill")
                    x_decode = forward_window(stage, x_decode, "decode", prefill)
                self.assertEqual(x_decode.shape, x_batch.shape)
                torch.testing.assert_close(x_decode, x_batch, rtol=1e-4, atol=1e-4)


class TestQ80Simulation(unittest.TestCase):
    def test_round_trip_matches_q8_0_blocks(self):
        from pipeline.quant import q8_0_round_trip
        x = torch.randn(3, 64)
        x[0, :32] = 0  # an all-zero block stays zero
        y = q8_0_round_trip(x)
        self.assertTrue(torch.equal(y[0, :32], torch.zeros(32)))
        d = x[1, 32:].abs().max() / 127
        self.assertLessEqual((y[1, 32:] - x[1, 32:]).abs().max().item(), d.item() * 0.5 + 1e-3)
        self.assertEqual(len(torch.unique(torch.round(y[2, :32] / y[2, :32].abs().max() * 127))), len(torch.unique(y[2, :32])))

    def test_setting_names(self):
        from pipeline.quality import parse_setting
        self.assertEqual(parse_setting("q8_0-sim")["quant"], "q8_0-sim")
        self.assertEqual((parse_setting("bf16/int8w+wire-bf16")["dtype"], parse_setting("bf16/int8w")["quant"]),
                         ("bf16", "int8w"))


class TestRetryAfter(unittest.TestCase):
    def test_parses_seconds_and_http_dates(self):
        from transport.client import parse_retry_after
        self.assertEqual(parse_retry_after("120"), 120.0)
        self.assertIsNone(parse_retry_after(None))
        self.assertIsNone(parse_retry_after("soon"))
        self.assertAlmostEqual(parse_retry_after("Sun, 06 Dec 2026 07:00:30 GMT", now=1796540400.0), 30.0)
        self.assertEqual(parse_retry_after("Sun, 06 Dec 2026 06:00:00 GMT", now=1796540400.0), 0.0)


class TestVerifyChain(unittest.TestCase):
    """Readiness requires one immutable revision and a complete, ordered layer layout."""

    def test_complete_chain_is_ready(self):
        self.assertEqual(verify_chain(GOOD_CHAIN), [])
        self.assertEqual(verify_chain(GOOD_CHAIN, "0-2,2-4,4-6,6-8"), [])
        hub = [dict(e, revision=SHA + ":0-2,2-4,4-6,6-8") for e in GOOD_CHAIN]
        self.assertEqual(verify_chain(hub), [])

    def assertProblem(self, chain, text, expected=None):
        problems = verify_chain(chain, expected)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_missing_stages(self):
        self.assertProblem([], "no stages answered")
        self.assertProblem(GOOD_CHAIN[:3], "3 of 4 stages answered")
        self.assertProblem(GOOD_CHAIN[:3], "layers 6-8 are missing after the last stage")
        # stage 1 forwards straight to stage 3: stage 2 and its layers are missing
        skipped = [GOOD_CHAIN[0], GOOD_CHAIN[1], GOOD_CHAIN[3]]
        self.assertProblem(skipped, "stages answered in order [0, 1, 3]")
        self.assertProblem(skipped, "layers 4-6 are missing before stage 3")

    def test_overlapping_stages(self):
        chain = [GOOD_CHAIN[0], stage_info(1, 1, 4), GOOD_CHAIN[2], GOOD_CHAIN[3]]
        self.assertProblem(chain, "stage 1 layers 1-4 overlap the previous stage, which ends at 2")
        self.assertProblem([GOOD_CHAIN[0], stage_info(1, 2, 2), *GOOD_CHAIN[2:]], "empty layer range")

    def test_out_of_order_stages(self):
        chain = [GOOD_CHAIN[0], GOOD_CHAIN[2], GOOD_CHAIN[1], GOOD_CHAIN[3]]
        self.assertProblem(chain, "stages answered in order [0, 2, 1, 3]")
        self.assertProblem(chain, "overlap")
        self.assertProblem(GOOD_CHAIN, "differs from the configured 0-3,3-4,4-6,6-8", "0-3,3-4,4-6,6-8")

    def test_revision_must_be_one_immutable_commit(self):
        self.assertProblem([dict(e, revision="main") for e in GOOD_CHAIN], "not an immutable")
        self.assertProblem([dict(e, revision="r1") for e in GOOD_CHAIN], "not an immutable")
        other = "f" * 40
        self.assertProblem([*GOOD_CHAIN[:3], dict(GOOD_CHAIN[3], revision=other)], "stage 3 has revision")
        self.assertProblem([*GOOD_CHAIN[:3], dict(GOOD_CHAIN[3], model="other/model")], "stage 3 has model")
        self.assertProblem([*GOOD_CHAIN[:3], dict(GOOD_CHAIN[3], stages=5)], "stage 3 has stages")


class TestStopText(unittest.TestCase):
    def test_stop_string_split_across_pieces_is_never_streamed(self):
        from pipeline.serve import StopText
        for pieces, stops, sent in ((["Hello <", "/st", "op> more"], ["</stop>"], "Hello "),
                                    (["ab", "c"], ["bc"], "a"),
                                    (["a<", "b"], ["<x"], "a<b"),  # a held-back prefix that does not complete
                                    (["xy", "z", "!"], ["yz!", "z"], "xy"),  # the earliest stop wins
                                    (["no stop here"], [], "no stop here")):
            filtered, out = StopText(stops), []
            for piece in pieces:
                out.append(filtered.push(piece))
                if filtered.hit:
                    break
            if not filtered.hit:
                out.append(filtered.flush())
            self.assertEqual("".join(out), sent, (pieces, stops))
        filtered = StopText(["</stop>"])
        self.assertEqual(filtered.push("Hello <"), "Hello ")  # "<" could start the stop string: held back
        self.assertEqual(filtered.push("/st"), "")
        self.assertEqual(filtered.push("op>"), "")
        self.assertTrue(filtered.hit)


class TestChatApiValidation(unittest.TestCase):
    """Requests are validated, bounded and admitted before any generation starts."""

    def serve(self, coordinator, **limits):
        from pipeline.serve import Api, ApiServer
        api = Api(coordinator, FakeTokenizer(), "cpu-mesh", "k" * 24, 4, **{"max_tokens": 16, **limits})
        server = ApiServer(("127.0.0.1", 0), api)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return api, f"http://127.0.0.1:{server.server_address[1]}"

    def request(self, url, body=None, method="POST", raw=None):
        import urllib.error
        import urllib.request
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        request = urllib.request.Request(url, data, {"Authorization": "Bearer " + "k" * 24,
                                                     "Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.headers, response.read().decode()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.headers, error.read().decode()

    def chat(self, url, **body):
        return self.request(url + "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, **body})

    def test_invalid_requests_are_rejected_without_generating(self):
        coordinator = StubCoordinator([11, 12])
        _, url = self.serve(coordinator)
        cases = [({"messages": []}, "messages"),
                 ({"messages": [{"role": "robot", "content": "x"}]}, "messages[0].role"),
                 ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, "messages[0].content"),
                 ({"max_tokens": 0}, "max_tokens"), ({"max_tokens": 17}, "max_tokens"),
                 ({"max_tokens": "8"}, "max_tokens"), ({"temperature": 3}, "temperature"),
                 ({"top_p": 0}, "top_p"), ({"seed": 1.5}, "seed"), ({"n": 2}, "n"),
                 ({"stop": ["a", "b", "c", "d", "e"]}, "stop"), ({"stop": [""]}, "stop"),
                 ({"stream": "yes"}, "stream"), ({"chat_template_kwargs": {"tokenize": False}}, "chat_template_kwargs"),
                 ({"cpu_shard": {"k": 99}}, "k")]
        for body, param in cases:
            code, _, text = self.chat(url, **body)
            self.assertEqual(code, 400, body)
            self.assertEqual(json.loads(text)["error"]["param"], param, body)
        code, _, text = self.chat(url, model="other")
        self.assertEqual((code, json.loads(text)["error"]["type"]), (404, "model_not_found"))
        code, _, _ = self.request(url + "/v1/chat/completions", raw=b"{not json")
        self.assertEqual(code, 400)
        code, _, _ = self.request(url + "/v1/chat/completions", raw=b"[1, 2]")
        self.assertEqual(code, 400)
        self.assertEqual(coordinator.calls, [])
        code, _, text = self.chat(url, messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
        self.assertEqual(code, 200, text)

    def test_request_size_and_context_are_bounded(self):
        coordinator = StubCoordinator([11, 12])
        _, url = self.serve(coordinator, max_body=512, max_context=8)
        code, _, text = self.chat(url, messages=[{"role": "user", "content": "x" * 600}])
        self.assertEqual(code, 413, text)
        # the fake template makes a 3-token prompt: 3 + 6 > 8
        code, _, text = self.chat(url, max_tokens=6)
        self.assertEqual(code, 400)
        self.assertIn("exceeds the 8-token context", json.loads(text)["error"]["message"])
        self.assertEqual(coordinator.calls, [])
        code, _, text = self.chat(url, max_tokens=5)
        self.assertEqual(code, 200, text)
        code, _, text = self.chat(url, max_tokens=None)  # the default fits the remaining context
        self.assertEqual(code, 200, text)

    def test_concurrent_sessions_are_bounded(self):
        release = threading.Event()

        class Blocking(StubCoordinator):
            def _run(self, on_step):
                release.wait(30)
                yield from super()._run(on_step)

        api, url = self.serve(Blocking([11, 2]), max_concurrent=2)
        results = []
        workers = [threading.Thread(target=lambda: results.append(self.chat(url)[0])) for _ in range(2)]
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + 10
        while api.slots._value and time.monotonic() < deadline:
            time.sleep(0.01)
        code, headers, text = self.chat(url)
        self.assertEqual((code, json.loads(text)["error"]["type"]), (429, "rate_limit_exceeded"))
        self.assertEqual(headers.get("Retry-After"), "5")
        release.set()
        for worker in workers:
            worker.join(30)
        self.assertEqual(results, [200, 200])
        self.assertEqual(self.chat(url)[0], 200)  # slots are returned

    def test_stop_string_across_streamed_chunks(self):
        # FakeTokenizer streams "t11 ", "t12 ", "t13 ": the stop string "1 t12" spans the first two chunks
        _, url = self.serve(StubCoordinator([11, 12, 13]))
        code, _, text = self.chat(url, stream=True, stop="1 t12")
        self.assertEqual(code, 200)
        events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
        content = [e["choices"][0]["delta"].get("content") for e in events if e["choices"]]
        self.assertEqual("".join(c for c in content if c), "t1")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")
        self.assertIn("data: [DONE]", text)
        code, _, text = self.chat(url, stop=["1 t12"])
        self.assertEqual(json.loads(text)["choices"][0]["message"]["content"], "t1")

    def test_unready_pipeline_rejects_discovery_and_new_chats(self):
        broken = [GOOD_CHAIN[0], GOOD_CHAIN[2], GOOD_CHAIN[1], GOOD_CHAIN[3]]
        for runtime, problem in ((StubRuntime(GOOD_CHAIN[:3]), "3 of 4 stages answered"),
                                 (StubRuntime(broken), "stages answered in order"),
                                 (StubRuntime([*GOOD_CHAIN[:1], stage_info(1, 1, 4), *GOOD_CHAIN[2:]]), "overlap"),
                                 (StubRuntime(error=TimeoutError("stage 1 timed out")), "unreachable")):
            coordinator = StubCoordinator([11, 2], runtime=runtime)
            api, url = self.serve(coordinator, ready_timeout=0.5)
            for code, headers, text in (self.request(url + "/v1/models", method="GET"), self.chat(url),
                                        self.chat(url, stream=True)):
                self.assertEqual(code, 503, problem)
                self.assertEqual(headers.get("Retry-After"), "30")
                self.assertEqual(json.loads(text)["error"]["type"], "pipeline_unavailable")
                self.assertIn(problem, json.loads(text)["error"]["message"])
            self.assertEqual(self.request(url + "/health", method="GET")[0], 503)
            self.assertEqual(coordinator.calls, [])
            self.assertEqual(runtime.probes, 1)  # failed probes are cached briefly, not repeated per request
        api, url = self.serve(StubCoordinator([11, 2]))
        self.assertEqual(self.request(url + "/v1/models", method="GET")[0], 200)
        code, _, text = self.request(url + "/v1/pipeline", method="GET")
        self.assertEqual((code, json.loads(text)["ready"]), (200, True))

    def test_stage_failure_invalidates_cached_readiness(self):
        from pipeline.runtime import StageUnavailable
        runtime = StubRuntime()
        _, url = self.serve(StubCoordinator([], StageUnavailable("stage 2 down"), runtime=runtime))
        self.assertEqual(self.chat(url)[0], 503)
        self.assertEqual(runtime.probes, 1)
        self.request(url + "/v1/models", method="GET")
        self.assertEqual(runtime.probes, 2)  # the failure forced a fresh probe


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
