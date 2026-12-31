"""Local Artifact Transfer Overwatch: tracks inputs, SHA-256 arrivals, and privacy taint (C1, C5)."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yamelias.core.cache import sha256_path
from yamelias.core.errors import StepExecutionError
from yamelias.core.events import EventLog
from yamelias.core.workflow import ExpandedJob, SaveRuleConfig, StorageRootConfig


@dataclass(frozen=True)
class StagedInputs:
    """Resolved input paths, content SHA-256 digests, and propagated privacy taint for one job."""

    resolved: dict[str, Any]
    digests: dict[str, Any]
    tainted: bool = False
    taint_sources: tuple[str, ...] = field(default_factory=tuple)


def _digest_output_value(val: Any) -> str:
    """Hash a single path or deterministically hash every file in a list/dict of output paths."""
    if isinstance(val, str):
        return sha256_path(val)
    if isinstance(val, list):
        nested = [_digest_output_value(item) for item in val]
        return hashlib.sha256(json.dumps(nested, separators=(",", ":")).encode("utf-8")).hexdigest()
    if isinstance(val, dict):
        nested_map = {str(k): _digest_output_value(v) for k, v in sorted(val.items())}
        return hashlib.sha256(json.dumps(nested_map, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return sha256_path(str(val))


class ArtifactOverwatch:
    """Runtime control plane managing artifact arrival and privacy taint across workflow edges."""

    def __init__(self, *, matrix_groups: dict[str, tuple[str, ...]] | None = None) -> None:
        self._groups = dict(matrix_groups or {})

    def _resolve_ref_jobs(self, from_job: str, produced: dict[str, dict[str, Any]]) -> list[str]:
        if from_job in produced:
            return [from_job]
        if from_job in self._groups:
            return list(self._groups[from_job])
        return [from_job]

    def _stage_one_item(
        self,
        item: Any,
        *,
        consumer_job: ExpandedJob,
        produced: dict[str, dict[str, Any]],
        tainted_jobs: set[str],
        event_log: EventLog | None,
        is_list: bool,
    ) -> tuple[list[Any], list[str], list[str]]:
        """Return ``(resolved_items, digest_items, taint_sources)`` for one input item."""
        if isinstance(item, str):
            p = str(Path(item).resolve())
            return [p], [sha256_path(p)], []
        if isinstance(item, dict) and "path" in item:
            p = str(Path(item["path"]).resolve())
            taints = [p] if item.get("private") else []
            return [p], [sha256_path(p)], taints
        if isinstance(item, dict) and "from" in item and "output" in item:
            from_job = str(item["from"])
            out_slot = str(item["output"])
            targets = self._resolve_ref_jobs(from_job, produced)
            if len(targets) > 1 and not is_list:
                targets = [targets[0]]
            vals: list[Any] = []
            digests: list[str] = []
            taints: list[str] = []
            for prod_id in targets:
                prod_outs = produced.get(prod_id)
                if prod_outs is None or out_slot not in prod_outs or prod_outs[out_slot] is None:
                    raise StepExecutionError(
                        code="YAM-RUN-013",
                        stage=consumer_job.step,
                        origin=consumer_job.job_id,
                        cause=f"Upstream job '{prod_id}' did not produce required output '{out_slot}'.",
                    )
                val = prod_outs[out_slot]
                digest = _digest_output_value(val)
                if event_log is not None:
                    event_log.emit(
                        "arrived_local",
                        job_id=consumer_job.job_id,
                        step=consumer_job.step,
                        data={"from_job": prod_id, "output": out_slot, "sha256": digest},
                    )
                vals.append(val)
                digests.append(digest)
                if prod_id in tainted_jobs:
                    taints.append(f"{prod_id}.{out_slot}")
            return vals, digests, taints
        return [item], [str(item)], []

    def stage_inputs(
        self,
        job: ExpandedJob,
        produced_outputs: dict[str, dict[str, Any]],
        *,
        tainted_jobs: set[str] | None = None,
        event_log: EventLog | None = None,
    ) -> StagedInputs:
        """Stage all inputs for ``job``, emitting local Overwatch arrival events and tracking taint."""
        tainted_set = tainted_jobs or set()
        resolved: dict[str, Any] = {}
        digests: dict[str, Any] = {}
        taint_sources: list[str] = [f"job:{job.job_id}"] if job.private else []

        for slot_name, raw_val in job.inputs.items():
            is_list = isinstance(raw_val, list)
            items = raw_val if is_list else [raw_val]
            slot_vals: list[Any] = []
            slot_digests: list[str] = []
            for item in items:
                v, d, t = self._stage_one_item(
                    item,
                    consumer_job=job,
                    produced=produced_outputs,
                    tainted_jobs=tainted_set,
                    event_log=event_log,
                    is_list=is_list,
                )
                slot_vals.extend(v)
                slot_digests.extend(d)
                taint_sources.extend(t)
            resolved[slot_name] = slot_vals if is_list else slot_vals[0]
            digests[slot_name] = slot_digests if is_list else slot_digests[0]

        return StagedInputs(
            resolved=resolved,
            digests=digests,
            tainted=bool(taint_sources),
            taint_sources=tuple(dict.fromkeys(taint_sources)),
        )

    def _copy_durable(self, src: Path, dst: Path) -> Path:
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst)
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst

    def _resolve_save_source(
        self,
        save_name: str,
        rule: SaveRuleConfig,
        storage_roots: dict[str, StorageRootConfig],
        produced_outputs: dict[str, dict[str, Any]],
        event_log: EventLog | None,
    ) -> tuple[StorageRootConfig, Path]:
        origin = f"save.{save_name}"
        root = storage_roots.get(rule.to)
        if rule.to.strip().lower() == "colab" or (root is not None and root.ephemeral):
            err = StepExecutionError(
                code="YAM-SEC-001",
                stage="overwatch",
                origin=origin,
                cause=f"Storage root '{rule.to}' is ephemeral/Colab and forbidden as a 'save:' target.",
                hint="Save outputs only to durable storage roots with ephemeral: false.",
            )
            if event_log is not None:
                event_log.emit("taint_blocked", error=err.to_dict(), data={"save": save_name, "to": rule.to})
            raise err
        if root is None:
            raise StepExecutionError(code="YAM-CFG-015", stage="overwatch", origin=origin, cause=f"Unknown storage root '{rule.to}'.")
        prod_outs = produced_outputs.get(rule.from_job)
        if not prod_outs or rule.output not in prod_outs or not prod_outs[rule.output]:
            raise StepExecutionError(
                code="YAM-RUN-013",
                stage="overwatch",
                origin=origin,
                cause=f"Cannot save '{rule.from_job}.{rule.output}': output was not produced.",
            )
        src_val = prod_outs[rule.output]
        if not isinstance(src_val, str) or not Path(src_val).exists():
            raise StepExecutionError(
                code="YAM-RUN-013",
                stage="overwatch",
                origin=origin,
                cause=f"Cannot save '{rule.from_job}.{rule.output}': source path '{src_val}' does not exist.",
            )
        return root, Path(src_val)

    def promote_saves(
        self,
        *,
        workflow_name: str,
        run_id: str,
        save_rules: dict[str, SaveRuleConfig],
        storage_roots: dict[str, StorageRootConfig],
        produced_outputs: dict[str, dict[str, Any]],
        tainted_jobs: set[str],
        redacted_reports: set[str],
        event_log: EventLog | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Promote chosen outputs to durable storage roots, enforcing Colab ban and privacy taint."""
        saved: dict[str, dict[str, Any]] = {}
        for save_name, rule in save_rules.items():
            origin = f"save.{save_name}"
            root, src_path = self._resolve_save_source(save_name, rule, storage_roots, produced_outputs, event_log)
            is_redacted_report = rule.output == "report" and rule.from_job in redacted_reports
            if rule.redact_samples and not is_redacted_report:
                err = StepExecutionError(
                    code="YAM-SEC-001",
                    stage="overwatch",
                    origin=origin,
                    cause=f"save.{save_name}.redact_samples=true requires a redacted report output from '{rule.from_job}'.",
                    hint=f"Set redact_samples: true on job '{rule.from_job}' (and any merged report producers).",
                )
                if event_log is not None:
                    event_log.emit("taint_blocked", job_id=rule.from_job, error=err.to_dict(), data={"save": save_name, "to": rule.to})
                raise err

            is_tainted = (rule.from_job in tainted_jobs) and not is_redacted_report
            if is_tainted and not root.allow_private:
                err = StepExecutionError(
                    code="YAM-SEC-001",
                    stage="overwatch",
                    origin=origin,
                    cause=(
                        f"Blocked saving private-tainted '{rule.from_job}.{rule.output}' "
                        f"to untrusted storage root '{rule.to}' (allow_private=false)."
                    ),
                    hint=(
                        f"Set allow_private: true on storage root '{rule.to}', "
                        f"or set redact_samples: true on upstream job(s) to export a redacted report."
                    ),
                )
                if event_log is not None:
                    event_log.emit(
                        "taint_blocked",
                        job_id=rule.from_job,
                        error=err.to_dict(),
                        data={"save": save_name, "output": rule.output, "to": rule.to},
                    )
                raise err

            root_resolved = Path(root.path).resolve()
            dst_path = (root_resolved / workflow_name / run_id / save_name / src_path.name).resolve()
            if not dst_path.is_relative_to(root_resolved):
                err = StepExecutionError(
                    code="YAM-SEC-001",
                    stage="overwatch",
                    origin=origin,
                    cause=f"Save destination '{dst_path}' escapes storage root '{root_resolved}'.",
                    hint="Use safe identifier names without '..' or path separators for workflow and save keys.",
                )
                if event_log is not None:
                    event_log.emit("taint_blocked", job_id=rule.from_job, error=err.to_dict(), data={"save": save_name, "to": rule.to})
                raise err
            self._copy_durable(src_path, dst_path)
            digest = sha256_path(dst_path)
            rec = {
                "from": rule.from_job,
                "output": rule.output,
                "to": rule.to,
                "destination": str(dst_path),
                "sha256": digest,
                "tainted": is_tainted,
                "redacted": is_redacted_report,
            }
            saved[save_name] = rec
            if event_log is not None:
                event_log.emit("saved", job_id=rule.from_job, data={"save": save_name, **rec})
        return saved
