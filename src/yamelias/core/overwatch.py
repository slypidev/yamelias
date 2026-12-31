"""Local Artifact Transfer Overwatch: tracks inputs, SHA-256 arrivals, and privacy taint (C1, C5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yamelias.core.cache import sha256_path
from yamelias.core.errors import StepExecutionError
from yamelias.core.events import EventLog
from yamelias.core.workflow import ExpandedJob


@dataclass(frozen=True)
class StagedInputs:
    """Resolved input paths, content SHA-256 digests, and propagated privacy taint for one job."""

    resolved: dict[str, Any]
    digests: dict[str, Any]
    tainted: bool = False
    taint_sources: tuple[str, ...] = field(default_factory=tuple)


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
                digest = sha256_path(val) if isinstance(val, str) else sha256_path(str(val))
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
