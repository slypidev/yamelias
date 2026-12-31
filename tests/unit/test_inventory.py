"""Tests for the private inventory, `-i`/`--limit`, and routing of jobs to machines (T4.1)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli.main import cli
from yamelias.cli.workflow_runner import plan_workflow_run, run_workflow
from yamelias.core.errors import YameliasError
from yamelias.core.events import EventLog, summarize_run_events
from yamelias.core.executor import DispatchRouter, JobResult, JobSpec, LocalProcessExecutor
from yamelias.core.inventory import (
    InventoryConfig,
    MachineConfig,
    describe_inventory,
    load_inventory,
    resolve_target_machines,
    select_machines,
)
from yamelias.core.registry import PortSpec, StepDescriptor, workflow_steps
from yamelias.core.workflow import load_and_validate_workflow

FAKE_TOKEN = "hf_" + "a1B2c3D4e5F6g7H8i9J0"
CLEAN_SETTINGS = {
    "config": {
        "filter_language": False,
        "remove_stopwords": False,
        "fix_contractions": False,
        "prepare_dataset": False,
        "generate_report": True,
    }
}


class FakeRemote:
    """Remote executor that records what it receives and 'runs' preprocessing without a subprocess."""

    def __init__(self, *, failures: int = 0) -> None:
        self.jobs: list[JobSpec] = []
        self.failures = failures

    def submit(
        self,
        job: JobSpec,
        resolved_inputs: dict[str, Any],
        *,
        event_log: EventLog | None = None,
        cancel_event: threading.Event | None = None,
    ) -> JobResult:
        self.jobs.append(job)
        if len(self.jobs) <= self.failures:
            return JobResult(job.job_id, "failed", job.attempt, 1, 0.0, error={"code": "YAM-RUN-000", "cause": "lost"})
        outputs = {}
        for name in ("corpus", "settings", "report"):
            path = Path(job.job_dir) / f"{name}.txt"
            path.write_text(name, encoding="utf-8")
            outputs[name] = str(path)
        return JobResult(job.job_id, "ok", job.attempt, 0, 0.0, outputs=outputs)


class InventoryTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "posts.csv"
        pd.DataFrame({"title": ["One", "Two"], "content_text": ["First note.", "Second note."], "label": ["a", "b"]}).to_csv(
            self.csv, index=False
        )

    def write(self, name: str, data: dict[str, Any]) -> Path:
        path = self.root / name
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return path

    def inventory(self, **data: Any) -> Path:
        return self.write("inventory.yml", data)

    def workflow(self, jobs: dict[str, Any] | None = None, **extra: Any) -> Path:
        jobs = jobs or {"clean": self.clean_job()}
        runtime = {"experiments_dir": str(self.root / "experiments"), "n_jobs": 1, "device": "cpu"}
        return self.write("wf.yml", {"name": "demo", "runtime": runtime, "jobs": jobs, **extra})

    def clean_job(self, *, private: bool = False, **extra: Any) -> dict[str, Any]:
        files = [{"path": str(self.csv), "private": private}]
        return {"step": "preprocessing", "inputs": {"files": files}, "with": CLEAN_SETTINGS, **extra}

    def assert_error(self, code: str, call: Any, *args: Any, words: tuple[str, ...] = (), **kwargs: Any) -> YameliasError:
        with self.assertRaises(YameliasError) as ctx:
            call(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code, str(ctx.exception))
        for word in words:
            self.assertIn(word, str(ctx.exception))
        return ctx.exception

    def cli_json(self, *args: Any, code: int = 0) -> dict[str, Any]:
        result = CliRunner().invoke(cli, [*map(str, args), "--json"])
        self.assertEqual(result.exit_code, code, result.output)
        return json.loads(result.stdout)


class LoadInventoryTests(InventoryTestCase):
    def test_full_inventory_with_env_vars(self) -> None:
        path = self.inventory(
            **{"x-note": "ignored"},
            machines={
                "local": {"capabilities": {"ram_gb": 32}},
                "desktop": {
                    "groups": ["gpu"],
                    "allow_private": True,
                    "capabilities": {
                        "gpu": True,
                        "gpu_name": "${YAM_TEST_GPU}",
                        "vram_gb": 12,
                        "extras": ["classification", "llm"],
                        "library_versions": {"scikit_learn": "1.7.2", "torch": "2.9"},
                    },
                    "storage_roots": {"d_models": {"path": "D:/models"}},
                    "max_concurrent_jobs": 2,
                },
                "free": {"kind": "colab_free", "groups": ["gpu"], "storage_roots": {"drive": {"path": "/content/drive"}}},
                "paid": {"kind": "colab_paid", "ephemeral": True, "colab_accelerator": "A100"},
            },
            groups={"trusted": ["local", "desktop"]},
            storage_roots={"vault": {"path": "${YAM_TEST_ROOT:-/srv/vault}", "allow_private": False}},
        )
        with mock.patch.dict(os.environ, {"YAM_TEST_GPU": "RTX 4070"}):
            inv = load_inventory(path)
        local, desktop = inv.machines["local"], inv.machines["desktop"]
        self.assertEqual((local.kind, local.allow_private, local.ephemeral), ("local", True, False))
        self.assertEqual((desktop.kind, desktop.ephemeral, desktop.max_concurrent_jobs), ("worker", False, 2))
        self.assertEqual(desktop.capabilities.gpu_name, "RTX 4070")
        self.assertEqual(desktop.capabilities.library_versions, {"scikit-learn": "1.7.2", "torch": "2.9"})
        self.assertTrue(inv.machines["free"].ephemeral and inv.machines["paid"].ephemeral)
        self.assertTrue(inv.machines["free"].storage_roots["drive"].ephemeral)
        self.assertEqual(inv.all_groups(), {"trusted": ("local", "desktop"), "gpu": ("desktop", "free")})
        self.assertEqual((inv.storage_roots["vault"].path, inv.storage_roots["vault"].allow_private), ("/srv/vault", False))

    def test_local_always_exists(self) -> None:
        for inv in (InventoryConfig(), load_inventory(self.inventory(machines={"pc": None}))):
            local = inv.machines["local"]
            self.assertEqual((local.kind, local.allow_private, local.ephemeral), ("local", True, False))
        strict = load_inventory(self.inventory(machines={"local": {"allow_private": False}}))
        self.assertFalse(strict.machines["local"].allow_private)

    def test_secrets_are_rejected_and_never_shown(self) -> None:
        cases: list[dict[str, Any]] = [
            {"machines": {"pc": {"password": "hunter2"}}},
            {"machines": {"pc": {"worker_token": "hunter2"}}},
            {"machines": {"pc": {"notes": FAKE_TOKEN}}},
            {"machines": {"pc": {"notes": "login with password=hunter2"}}},
            {"machines": {"pc": {"notes": "${YAM_TEST_SECRET}"}}},
            {"storage_roots": {"db": {"path": "mysql://ana:hunter2@host/db"}}},
        ]
        for data in cases:
            with self.subTest(data=data), mock.patch.dict(os.environ, {"YAM_TEST_SECRET": FAKE_TOKEN}):
                error = self.assert_error("YAM-CFG-003", load_inventory, self.inventory(**data))
                self.assertNotIn("hunter2", str(error))
                self.assertNotIn(FAKE_TOKEN, str(error))

    def test_ordinary_names_are_not_taken_for_secrets(self) -> None:
        load_inventory(
            self.inventory(
                machines={"pc": {"capabilities": {"library_versions": {"tokenizers": "0.22"}}, "notes": "Needs the VPN."}},
                storage_roots={"cache": {"path": "/data/hf_cache_directory_models"}, "sk": {"path": "/sk-learn-models-archive"}},
            )
        )

    def test_invalid_files_and_names(self) -> None:
        cases: list[tuple[str, dict[str, Any], str]] = [
            ("YAM-CFG-001", {"machines": {"pc": {"allow_privat": True}}}, "allow_private"),
            ("YAM-CFG-001", {"machines": {"../pc": {}}}, "machine name"),
            ("YAM-CFG-001", {"machines": {"PC": {}, "pc": {}}}, "case"),
            ("YAM-CFG-001", {"machines": {"pc": {"groups": ["a,b"]}}}, "group name"),
            ("YAM-CFG-001", {"storage_roots": {"a/b": {"path": "x"}}}, "storage root name"),
            ("YAM-CFG-001", {"groups": {"gpu": ["ghost"]}}, "ghost"),
            ("YAM-CFG-001", {"groups": {"local": ["local"]}}, "both a machine and a group"),
            ("YAM-CFG-001", {"machines": {"local": {"kind": "colab_free", "ephemeral": True}}}, "kind: local"),
            ("YAM-CFG-001", {"machines": {"pc": {"capabilities": {"library_versions": {"torch": 2.1}}}}}, "string"),
            ("YAM-CFG-001", {"machines": {"pc": {"capabilities": {"library_versions": {"torch": "new"}}}}}, "major.minor"),
            ("YAM-CFG-001", {"machines": {"pc": {"colab_accelerator": "T4"}}}, "colab_free"),
            ("YAM-CFG-002", {"machines": {"pc": {"notes": "${YAM_TEST_UNSET}"}}}, "YAM_TEST_UNSET"),
        ]
        for code, data, word in cases:
            with self.subTest(data=data):
                self.assert_error(code, load_inventory, self.inventory(**data), words=(word,))
        self.assert_error("YAM-CFG-004", load_inventory, self.root / "missing.yml")
        latin = self.root / "latin.yml"
        latin.write_bytes("groups: {ñ: []}".encode("latin-1"))
        self.assert_error("YAM-CFG-005", load_inventory, latin, words=("UTF-8",))

    def test_colab_can_never_be_durable(self) -> None:
        for kind in ("colab_free", "colab_paid"):
            root = {"path": "/content/x", "ephemeral": False}
            for machine, origin in (
                ({"ephemeral": False}, "machines.nb.ephemeral"),
                ({"storage_roots": {"drive": root}}, "machines.nb.storage_roots.drive"),
            ):
                with self.subTest(kind=kind, machine=machine):
                    path = self.inventory(machines={"nb": {"kind": kind, **machine}})
                    self.assertEqual(self.assert_error("YAM-SEC-001", load_inventory, path).origin, origin)
            self.assert_error("YAM-SEC-001", MachineConfig, kind=kind, ephemeral=False)
        for data in (
            {"storage_roots": {"Colab": {"path": "/x", "ephemeral": False}}},
            {"machines": {"nb": {"kind": "colab_free"}}, "storage_roots": {"nb": {"path": "/x", "ephemeral": False}}},
        ):
            self.assert_error("YAM-SEC-001", load_inventory, self.inventory(**data))


class ResolveTargetTests(InventoryTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.inv = InventoryConfig.model_validate(
            {
                "machines": {
                    "a": {"groups": ["gpu"], "capabilities": {"extras": ["all"], "library_versions": {"sklearn": "1.7.1"}}},
                    "b": {"groups": ["gpu"], "allow_private": True, "capabilities": {"extras": ["llm"]}},
                    "c": {"kind": "colab_paid"},
                },
                "groups": {"cloud": ["c"], "none": []},
            }
        )

    def test_names_groups_and_limit(self) -> None:
        for runs_on, limit, expected in (
            ("a", None, ("a",)),
            ("gpu", None, ("a", "b")),
            ("cloud", None, ("c",)),
            ("gpu", "b", ("b",)),
            ("gpu", " c , b ,", ("b",)),
            ("gpu", "gpu,local", ("a", "b")),
            ("local", None, ("local",)),
        ):
            with self.subTest(runs_on=runs_on, limit=limit):
                self.assertEqual(resolve_target_machines(self.inv, runs_on, limit=limit), expected)
        self.assertEqual(select_machines(self.inv, "gpu,cloud"), ("a", "b", "c"))

    def test_no_machine_left(self) -> None:
        for runs_on, limit, word in (
            ("ghost", None, "ghost"),
            ("none", None, "none"),
            ("gpu", "cloud", "--limit"),
            ("gpu", "a,ghost", "ghost"),
            ("gpu", " , ", "empty"),
            ("gpu", "none", "limit"),
        ):
            with self.subTest(runs_on=runs_on, limit=limit):
                self.assert_error("YAM-CFG-016", resolve_target_machines, self.inv, runs_on, limit=limit, words=(word,))

    def test_private_jobs_only_go_to_trusted_machines(self) -> None:
        self.assertEqual(resolve_target_machines(self.inv, "gpu", private=True), ("b",))
        self.assertEqual(resolve_target_machines(self.inv, "local", private=True), ("local",))
        self.assert_error("YAM-SEC-001", resolve_target_machines, self.inv, "a", private=True)
        self.assert_error("YAM-SEC-001", resolve_target_machines, self.inv, "gpu", private=True, limit="a")

    def test_declared_capabilities_must_match(self) -> None:
        self.assertEqual(resolve_target_machines(self.inv, "gpu", required_extras=("classification",)), ("a",))
        self.assertEqual(resolve_target_machines(self.inv, "gpu", required_extras=("llm",)), ("b",))
        self.assertEqual(resolve_target_machines(self.inv, "c", required_extras=("llm",)), ("c",))  # nothing declared
        self.assert_error("YAM-CFG-016", resolve_target_machines, self.inv, "a", required_extras=("llm",), words=("llm",))
        same, other = {"scikit-learn": "1.7.0"}, {"scikit-learn": "1.6"}
        self.assertEqual(resolve_target_machines(self.inv, "a", required_versions=same), ("a",))
        self.assert_error("YAM-CFG-016", resolve_target_machines, self.inv, "a", required_versions=other, words=("1.7", "1.6"))


class RouterTests(InventoryTestCase):
    INVENTORY = {"machines": {"pc": {"groups": ["any"], "allow_private": True}, "open": {}, "nb": {"kind": "colab_paid"}}}

    def spec(self, runs_on: str, **extra: Any) -> JobSpec:
        job_dir = self.root / "job"
        job_dir.mkdir(exist_ok=True)
        return JobSpec(job_id="j", step="preprocessing", run_id="r", job_dir=job_dir, runs_on=runs_on, **extra)

    def test_each_kind_goes_to_its_executor(self) -> None:
        inv = InventoryConfig.model_validate(self.INVENTORY)
        worker, colab = FakeRemote(), FakeRemote()
        router = DispatchRouter(inv, backends={"worker": worker, "colab_paid": colab})
        ok = JobResult("j", "ok", 1, 0, 0.0)
        with mock.patch.object(LocalProcessExecutor, "submit", autospec=True, return_value=ok) as local:
            self.assertIs(router.submit(self.spec("local"), {}), ok)
        self.assertEqual(local.call_args.args[1].target_machine, "local")
        router.submit(self.spec("any"), {})
        router.submit(self.spec("pc"), {})
        router.submit(self.spec("nb", attempt_id="kept"), {})
        self.assertEqual([job.target_machine for job in worker.jobs], ["pc", "pc"])
        self.assertEqual(len({job.attempt_id for job in worker.jobs} - {""}), 2)
        self.assertEqual([(job.target_machine, job.attempt_id) for job in colab.jobs], [("nb", "kept")])

    def test_blocked_before_reaching_the_executor(self) -> None:
        worker = FakeRemote()
        inv = InventoryConfig.model_validate(self.INVENTORY)
        router = DispatchRouter(inv, backends={"worker": worker})
        self.assert_error("YAM-SEC-001", router.submit, self.spec("open", private=True), {})
        self.assert_error("YAM-SEC-001", router.submit, self.spec("any", private=True, target_machine="open"), {})
        self.assert_error("YAM-CFG-016", router.submit, self.spec("any", target_machine="open"), {})
        self.assertEqual(worker.jobs, [])
        self.assert_error("YAM-RUN-019", router.submit, self.spec("nb"), {}, words=("nb", "colab_paid"))
        self.assert_error("YAM-CFG-016", DispatchRouter, inv, limit="ghost")

    def test_a_group_prefers_a_machine_that_can_run_now(self) -> None:
        inv = InventoryConfig.model_validate({"machines": {"pc": {}}, "groups": {"mine": ["pc", "local"]}})
        self.assertEqual(DispatchRouter(inv).assign("mine").target_machine, "local")
        both = DispatchRouter(inv, backends={"worker": FakeRemote()}).assign("mine")
        self.assertEqual((both.target_machine, both.candidate_machines), ("pc", ("pc", "local")))
        self.assertTrue(any("no executor" in text for text in DispatchRouter(inv).assign("pc").warnings))

    def test_old_job_specs_still_work(self) -> None:
        job = JobSpec("j", "s", "r", self.root)
        self.assertEqual((job.attempt_id, job.target_machine, job.private, job.required_extras), ("", None, False, ()))


class WorkflowWithInventoryTests(InventoryTestCase):
    def test_taint_reaches_downstream_jobs_before_any_compute(self) -> None:
        reports = {"reports": [{"from": "clean", "output": "report"}]}
        path = self.workflow(
            {"clean": self.clean_job(private=True), "merge": {"step": "merge_reports", "runs_on": "pc", "inputs": reports}}
        )
        blocked = self.inventory(machines={"pc": {"allow_private": False}})
        for start in (plan_workflow_run, run_workflow):
            error = self.assert_error("YAM-SEC-001", start, path, inventory=blocked)
            self.assertEqual(error.origin, "jobs.merge.runs_on")
        self.assertEqual(self.cli_json("validate", path, "-i", blocked, code=1)["error"]["code"], "YAM-SEC-001")
        self.assertFalse((self.root / "experiments" / "demo").exists())

        mixed = self.inventory(machines={"open": {"groups": ["pcs"]}, "safe": {"groups": ["pcs"], "allow_private": True}})
        path.write_text(path.read_text(encoding="utf-8").replace("runs_on: pc", "runs_on: pcs"), encoding="utf-8")
        plan = {job["job_id"]: job for job in plan_workflow_run(path, inventory=mixed)["jobs"]}
        self.assertEqual((plan["merge"]["target_machine"], plan["merge"]["candidate_machines"]), ("safe", ["safe"]))
        self.assertTrue(plan["merge"]["private"])

    def test_missing_extra_fails_validation(self) -> None:
        inventory = self.inventory(machines={"pc": {"capabilities": {"extras": ["rag"]}}})
        for step in ("classification", "llm"):
            path = self.workflow({"train": {"step": step, "runs_on": "pc", "inputs": {"data": str(self.csv)}}})
            error = self.cli_json("validate", path, "-i", inventory, code=1)["error"]
            self.assertEqual((error["code"], error["origin"]), ("YAM-CFG-016", "jobs.train.runs_on"))
            self.assertIn(step, error["cause"])

    def test_models_need_the_same_scikit_learn(self) -> None:
        use = StepDescriptor("use_model", "use_model", workflow_steps()["merge_reports"].config_model, (), (PortSpec("model", "model"),), ())
        path = self.workflow(
            {
                "train": {"step": "classification", "runs_on": "old", "inputs": {"data": str(self.csv)}},
                "use": {"step": "use_model", "runs_on": "readers", "inputs": {"model": {"from": "train", "output": "best_model"}}},
            }
        )
        with mock.patch("yamelias.core.workflow.workflow_steps", lambda **_: {**workflow_steps(), "use_model": use}):
            wf = load_and_validate_workflow(path)

        def machine(version: str, *groups: str) -> dict[str, Any]:
            return {"groups": list(groups), "capabilities": {"library_versions": {"scikit-learn": version}}}

        machines = {"old": machine("1.6.1"), "new": machine("1.7.0", "readers")}
        router = DispatchRouter(InventoryConfig.model_validate({"machines": machines}))
        self.assert_error("YAM-CFG-016", router.plan, wf, words=("1.7", "1.6"))
        machines["same"] = machine("1.6.9", "readers")
        router = DispatchRouter(InventoryConfig.model_validate({"machines": machines}))
        self.assertEqual(router.plan(wf)["use"].target_machine, "same")

    def test_remote_backend_gets_a_new_attempt_id_for_each_retry(self) -> None:
        remote = FakeRemote(failures=1)
        inventory = self.inventory(machines={"pc": {"allow_private": True}})
        path = self.workflow({"clean": self.clean_job(private=True, runs_on="pc", retries=1)})
        result = run_workflow(path, inventory=inventory, backends={"worker": remote})
        self.assertEqual(result["run_status"], "ok", result)
        self.assertEqual(result["jobs"]["clean"]["target_machine"], "pc")
        self.assertEqual([(job.attempt, job.target_machine, job.private) for job in remote.jobs], [(1, "pc", True), (2, "pc", True)])
        self.assertEqual(len({job.attempt_id for job in remote.jobs}), 2)
        self.assertEqual(remote.jobs[0].required_extras, ("preprocessing",))

    def test_a_machine_without_executor_fails_only_its_job(self) -> None:
        inventory = self.inventory(machines={"pc": {}})
        path = self.workflow({"clean": self.clean_job(runs_on="pc")})
        result = run_workflow(path, inventory=inventory)
        self.assertEqual(result["run_status"], "failed")
        self.assertEqual(result["jobs"]["clean"]["error"]["code"], "YAM-RUN-019")
        status = summarize_run_events(result["run_dir"])
        self.assertEqual((status["status"], status["jobs"]["clean"]["status"]), ("failed", "failed"))

    def test_save_roots_of_the_inventory(self) -> None:
        save = {"corpus": {"from": "clean", "output": "corpus", "to": "vault"}}
        path = self.workflow(save=save)
        self.assert_error("YAM-CFG-015", run_workflow, path, words=("-i",))
        for data, word in (
            ({"machines": {"nb": {"kind": "colab_free", "storage_roots": {"vault": {"path": "/content"}}}}}, "ephemeral"),
            ({"storage_roots": {"vault": {"path": "/x", "ephemeral": True}}}, "ephemeral"),
            ({"machines": {"pc": {"storage_roots": {"vault": {"path": "/x"}}}}}, "machine 'pc'"),
        ):
            with self.subTest(data=data):
                error = self.cli_json("validate", path, "-i", self.inventory(**data), code=1)["error"]
                self.assertEqual(error["code"], "YAM-CFG-015")
                self.assertIn(word, error["cause"])

        # The workflow cannot loosen what the inventory says about the same root.
        loose = self.workflow(save=save, storage_roots={"vault": {"path": "/x", "allow_private": True}})
        strict = self.inventory(storage_roots={"vault": {"path": "/x", "allow_private": False}})
        self.assert_error("YAM-CFG-015", plan_workflow_run, loose, inventory=strict, words=("inventory",))
        twice = {"machines": {"local": {"storage_roots": {"v": {"path": "/a"}}}}, "storage_roots": {"v": {"path": "/b"}}}
        self.assert_error("YAM-CFG-015", load_inventory, self.inventory(**twice), words=("twice",))

    def test_real_local_run_saves_to_the_inventory_and_respects_privacy(self) -> None:
        vault, private = self.root / "vault", self.root / "private_root"
        inventory = self.inventory(
            storage_roots={"vault": {"path": str(vault), "allow_private": False}},
            machines={"local": {"storage_roots": {"safe": {"path": str(private)}, "unused": {"path": "/unused-root"}}}},
        )
        save = {"corpus": {"from": "clean", "output": "corpus", "to": "safe"}}
        path = self.workflow({"clean": self.clean_job(private=True)}, save=save)
        result = self.cli_json("run", path, "-i", inventory)
        self.assertEqual(result["run_status"], "ok")
        saved = Path(result["saved"]["corpus"]["destination"])
        self.assertTrue(saved.is_file() and saved.is_relative_to(private.resolve()))
        self.assertEqual(result["jobs"]["clean"]["target_machine"], "local")
        run_dir = Path(result["run_dir"])
        request = json.loads((run_dir / "jobs" / "clean" / "job_request.json").read_text(encoding="utf-8"))
        self.assertRegex(request["attempt_id"], r"^[0-9a-f]{32}$")
        # The run keeps the roots it used, so it can be read and resumed alone, but nothing else of the inventory.
        resolved = run_dir / "workflow.resolved.yml"
        self.assertEqual(set(load_and_validate_workflow(resolved).config.storage_roots), {"safe"})
        self.assertNotIn("unused-root", resolved.read_text(encoding="utf-8"))

        save["corpus"]["to"] = "vault"
        path = self.workflow({"clean": self.clean_job(private=True)}, save=save)
        self.assertEqual(self.cli_json("run", path, "-i", inventory, code=1)["error"]["code"], "YAM-SEC-001")
        self.assertFalse(vault.exists())


class InventoryCliTests(InventoryTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.path = self.inventory(
            machines={"pc": {"groups": ["gpu"], "storage_roots": {"disk": {"path": "/d"}}}, "nb": {"kind": "colab_free"}},
            storage_roots={"vault": {"path": "/v"}},
        )

    def test_inventory_check(self) -> None:
        info = self.cli_json("inventory", "check", "-i", self.path, "--limit", "gpu")
        self.assertEqual((info["status"], info["selected_machines"], info["groups"]), ("ok", ["pc"], {"gpu": ["pc"]}))
        self.assertEqual({name: m["selected"] for name, m in info["machines"].items()}, {"pc": True, "nb": False, "local": False})
        self.assertTrue(info["machines"]["nb"]["ephemeral"])
        self.assertEqual(info["storage_roots"]["vault"]["path"], "/v")
        text = CliRunner().invoke(cli, ["inventory", "check", "-i", str(self.path), "--limit", "gpu"])
        self.assertEqual(text.exit_code, 0, text.output)
        for word in ("pc (worker)", "nb (colab_free)", "vault", "disk", "group gpu", "Selected"):
            self.assertIn(word, text.output)
        self.assertEqual(self.cli_json("inventory", "check", "-i", self.path, "--limit", "x", code=1)["error"]["code"], "YAM-CFG-016")
        self.assertEqual(self.cli_json("inventory", "check", code=1)["error"]["code"], "YAM-CFG-012")

    def test_validate_and_check_show_the_machines(self) -> None:
        path = self.workflow({"clean": self.clean_job(runs_on="gpu")})
        machine = self.cli_json("validate", path, "-i", self.path)["machines"]["clean"]
        self.assertEqual((machine["target_machine"], machine["candidate_machines"]), ("pc", ["pc"]))
        plan = self.cli_json("run", path, "-i", self.path, "--limit", "gpu", "--check")
        self.assertEqual((plan["jobs"][0]["target_machine"], plan["jobs"][0]["candidate_machines"]), ("pc", ["pc"]))
        self.assertEqual(plan["inventory"], {**describe_inventory(load_inventory(self.path), limit="gpu")})
        self.assertTrue(any("capabilities.extras" in text for text in plan["jobs"][0]["warnings"]))
        self.assertFalse((self.root / "experiments" / "demo").exists())
        for command in (["validate"], ["run", "--check"]):
            text = CliRunner().invoke(cli, [*command, str(path), "-i", str(self.path)])
            self.assertEqual(text.exit_code, 0, text.output)
            self.assertIn("pc", text.stdout)
            self.assertIn("Warning: clean", text.stderr)
        error = self.cli_json("validate", path, "-i", self.path, "--limit", "local", code=1)["error"]
        self.assertEqual((error["code"], error["origin"]), ("YAM-CFG-016", "jobs.clean.runs_on"))

    def test_nothing_changes_without_an_inventory(self) -> None:
        path = self.workflow({"clean": self.clean_job(runs_on="anything")})
        self.assertNotIn("machines", self.cli_json("validate", path))
        plan = self.cli_json("run", path, "--check")
        self.assertNotIn("inventory", plan)
        self.assertNotIn("target_machine", plan["jobs"][0])

    def test_wrong_use_of_the_options(self) -> None:
        workflow = self.workflow()
        legacy = self.write("legacy.yml", {"runtime": {"n_jobs": 1}})
        for args in (
            ("validate", workflow, "--limit", "pc"),
            ("run", workflow, "--limit", "pc"),
            ("validate", legacy, "-i", self.path),
            ("run", legacy, "-i", self.path),
            ("run", legacy, "--limit", "pc"),
        ):
            with self.subTest(args=args):
                self.assertEqual(self.cli_json(*args, code=1)["error"]["code"], "YAM-CFG-012")


if __name__ == "__main__":
    unittest.main()
