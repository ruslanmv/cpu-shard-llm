import contextlib
import io
import json
import os
import types
import unittest
from unittest.mock import patch

from deploy import hf_jobs


START_FLAGS = ["--image", "example/cpu-mesh:testing", "--model", "org/model:Q4_K_M"]
GROUP = "cpu-mesh-0123456789abcdef"


def job(job_id, alias, stage="RUNNING"):
    return types.SimpleNamespace(
        id=job_id,
        labels={hf_jobs.CLUSTER_LABEL: GROUP, hf_jobs.ROLE_LABEL: alias},
        status=types.SimpleNamespace(stage=stage, message=None, expose_urls=[]),
    )


class TestHfJobs(unittest.TestCase):
    def test_default_dry_run_uses_four_cpus_and_one_authenticated_http_port(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(hf_jobs.main(["start", *START_FLAGS]), 0)
        plan = json.loads(output.getvalue())
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["estimated_usd_per_hour"], 0.05)
        self.assertEqual(len(plan["jobs"]), 4)
        self.assertEqual({spec["network_group"] for spec in plan["jobs"]}, {plan["cluster"]})
        workers, coordinator = plan["jobs"][:-1], plan["jobs"][-1]
        self.assertTrue(all(worker["expose"] is None for worker in workers))
        self.assertEqual(coordinator["expose"], [8080])
        self.assertEqual(coordinator["env"]["CPU_MESH_RPC_ALIASES"], "worker-1,worker-2,worker-3")
        self.assertEqual(coordinator["env"]["CPU_MESH_TENSOR_SPLIT"], "1,1,1,1")

    def test_partial_submission_discovers_and_cancels_unknown_job(self):
        first = job("first", "worker-1")
        unknown = job("unknown", "worker-2")

        class FakeApi:
            def __init__(self):
                self.canceled = []

            def whoami(self):
                return {"name": "owner"}

            def run_job(self, **options):
                if options["network_aliases"] == ["worker-1"]:
                    return first
                raise TimeoutError("response lost after submission")

            def list_jobs(self, *, labels, namespace):
                if labels == {hf_jobs.CLUSTER_LABEL: GROUP} and namespace == "owner":
                    return iter([first, unknown])
                raise AssertionError("incorrect rollback scope")

            def cancel_job(self, *, job_id, namespace):
                self.canceled.append((job_id, namespace))

        args = hf_jobs.make_parser().parse_args(["start", *START_FLAGS])
        api = FakeApi()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(TimeoutError):
            hf_jobs.launch_cluster(api, args, GROUP, hf_jobs.job_specs(args, GROUP))
        self.assertEqual(api.canceled, [("first", "owner"), ("unknown", "owner")])

    def test_passes_separate_model_secret_to_coordinator_only(self):
        class FakeApi:
            def __init__(self):
                self.options = []

            def run_job(self, **options):
                self.options.append(options)
                alias = options["network_aliases"][0]
                return job(f"id-{alias}", alias)

        args = hf_jobs.make_parser().parse_args([
            "start", *START_FLAGS, "--namespace", "org", "--coordinator-flavor", "cpu-upgrade",
            "--forward-model-token",
        ])
        api = FakeApi()
        with patch.dict(os.environ, {"CPU_MESH_HF_MODEL_TOKEN": "example-only"}), contextlib.redirect_stderr(io.StringIO()):
            result = hf_jobs.launch_cluster(api, args, GROUP, hf_jobs.job_specs(args, GROUP))
        self.assertTrue(all("secrets" not in options for options in api.options[:-1]))
        self.assertEqual(api.options[-1]["secrets"], {"HF_TOKEN": "example-only"})
        self.assertEqual(api.options[-1]["env"]["CPU_MESH_TENSOR_SPLIT"], "26,12,12,12")
        self.assertEqual(result["api_base"], "https://id-coordinator--8080.hf.jobs/v1")
        self.assertNotIn("example-only", json.dumps(result))

    def test_stop_skips_terminal_jobs_and_cancels_coordinator_first(self):
        canceled = []
        api = types.SimpleNamespace(cancel_job=lambda *, job_id, namespace: canceled.append(job_id))
        jobs = [job("one", "worker-1"), job("two", "worker-2", "COMPLETED"), job("root", "coordinator")]
        with contextlib.redirect_stderr(io.StringIO()):
            requested, failures = hf_jobs.cancel_jobs(api, "owner", jobs)
        self.assertEqual(canceled, ["root", "one"])
        self.assertEqual(requested, ["root", "one"])
        self.assertEqual(failures, [])
