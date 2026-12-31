"""Private ``inventory.yml``: machines, groups, durable storage roots, and which machine may run a job (S5, D10, D11)."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from yamelias.core.cache import _major_minor
from yamelias.core.config import _SECRET_TOKEN_PREFIXES, expand_env_vars, read_config_file
from yamelias.core.errors import ConfigError
from yamelias.core.options import validate_settings
from yamelias.core.workflow import _SAFE_ID_RE, StorageRootConfig

MachineKind = Literal["local", "worker", "colab_free", "colab_paid"]
COLAB_KINDS: frozenset[str] = frozenset({"colab_free", "colab_paid"})
LOCAL_MACHINE = "local"

# Extras of pyproject.toml that install other extras.
_EXTRA_BUNDLES: dict[str, set[str]] = {"all": {"mysql", "preprocessing", "topic", "classification"}}
_VERSION_RE = re.compile(r"(\d+)\.(\d+)(?:[.\-+a-zA-Z].*)?")
_SECRET_NAME = r"(?:password|passwd|pwd|secret|token|credential|api[_-]?key|access[_-]?key|private[_-]?key)s?"
_SECRET_KEY_RE = re.compile(rf"(?:^|[^a-z]){_SECRET_NAME}$", re.IGNORECASE)
_SECRET_VALUE_RES = (
    re.compile(rf"\b(?:{'|'.join(map(re.escape, _SECRET_TOKEN_PREFIXES))})(?:[A-Za-z0-9]+[-_])*[A-Za-z0-9]{{16,}}"),
    re.compile(rf"\b{_SECRET_NAME}\s*[=:]\s*[^\s$]", re.IGNORECASE),
    re.compile(r"://[^/\s:@]*:[^/\s@$]+@"),
)


def _target_error(origin: str, cause: str, hint: str | None = None) -> ConfigError:
    return ConfigError(code="YAM-CFG-016", origin=origin, cause=cause, hint=hint)


def _check_ids(names: Iterable[str], what: str) -> None:
    seen: dict[str, str] = {}
    for name in names:
        if not _SAFE_ID_RE.fullmatch(name) or ".." in name:
            raise ValueError(f"Invalid {what} {name!r}: use letters, digits, '.', '_' or '-' (no path separators or '..').")
        other = seen.setdefault(name.lower(), name)
        if other != name:
            raise ValueError(f"Duplicate {what} differing only by case: {other!r} and {name!r}.")


def _normalized(name: str) -> str:
    """Return the usual spelling of a library or extra: ``scikit_learn`` and ``sklearn`` are ``scikit-learn``."""
    plain = name.strip().lower().replace("_", "-")
    return "scikit-learn" if plain == "sklearn" else plain


def _version_line(version: str) -> str:
    """Return ``major.minor``, the part that decides whether a serialized model can be loaded."""
    match = _VERSION_RE.fullmatch(version.strip())
    if match is None:
        raise ValueError(f"Invalid version {version!r}: write at least major.minor, such as '1.7'.")
    return f"{match[1]}.{match[2]}"


class MachineCapabilities(BaseModel):
    """What a machine has. ``extras`` and ``library_versions`` are only checked when they are declared."""

    model_config = ConfigDict(extra="forbid")

    gpu: bool = False
    gpu_name: str | None = None
    vram_gb: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    ram_gb: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    extras: list[str] = Field(default_factory=list)
    library_versions: dict[str, str] = Field(default_factory=dict)

    @field_validator("extras")
    @classmethod
    def _normalize_extras(cls, value: list[str]) -> list[str]:
        return [_normalized(name) for name in value]

    @field_validator("library_versions")
    @classmethod
    def _normalize_versions(cls, value: dict[str, str]) -> dict[str, str]:
        for version in value.values():
            _version_line(version)
        return {_normalized(name): version.strip() for name, version in value.items()}

    def missing_extras(self, required: Iterable[str]) -> list[str] | None:
        """Return the missing extras, or None when this machine does not declare what it has."""
        if "extras" not in self.model_fields_set:
            return None
        installed = set(self.extras).union(*(_EXTRA_BUNDLES.get(name, set()) for name in self.extras))
        return sorted({_normalized(name) for name in required} - installed)


class MachineConfig(BaseModel):
    """One machine that can run jobs. Colab is always ephemeral, whatever the file says (D11)."""

    model_config = ConfigDict(extra="forbid")

    kind: MachineKind = "worker"
    groups: list[str] = Field(default_factory=list)
    allow_private: bool = False
    ephemeral: bool | None = None
    capabilities: MachineCapabilities = Field(default_factory=MachineCapabilities)
    storage_roots: dict[str, StorageRootConfig] = Field(default_factory=dict)
    max_concurrent_jobs: int = Field(default=1, ge=1)
    colab_accelerator: str | None = None
    colab_drive_root: str | None = None
    notes: str | None = None

    @property
    def is_colab(self) -> bool:
        return self.kind in COLAB_KINDS

    @field_validator("groups")
    @classmethod
    def _safe_groups(cls, value: list[str]) -> list[str]:
        _check_ids(value, "group name")
        return value

    @field_validator("storage_roots")
    @classmethod
    def _safe_roots(cls, value: dict[str, StorageRootConfig]) -> dict[str, StorageRootConfig]:
        _check_ids(value, "storage root name")
        return value

    @model_validator(mode="after")
    def _enforce_kind_rules(self) -> MachineConfig:
        if not self.is_colab:
            if self.colab_accelerator or self.colab_drive_root:
                raise ValueError("colab_accelerator and colab_drive_root need kind: colab_free or colab_paid.")
            self.ephemeral = bool(self.ephemeral)
            return self
        if self.ephemeral is False:
            raise _durable_colab_error("ephemeral")
        self.ephemeral = True
        self.storage_roots = {
            name: _ephemeral_root(root, f"storage_roots.{name}") for name, root in self.storage_roots.items()
        }
        return self


def _durable_colab_error(origin: str) -> ConfigError:
    return ConfigError(
        code="YAM-SEC-001",
        origin=origin,
        cause="Colab is always ephemeral: 'ephemeral: false' is not allowed.",
        hint="Remove 'ephemeral', and save outputs to a durable storage root of this computer.",
    )


def _ephemeral_root(root: StorageRootConfig, origin: str) -> StorageRootConfig:
    if "ephemeral" in root.model_fields_set and not root.ephemeral:
        raise _durable_colab_error(origin)
    return root.model_copy(update={"ephemeral": True})


class InventoryConfig(BaseModel):
    """All the machines of the user. The machine ``local``, this computer, always exists."""

    model_config = ConfigDict(extra="forbid")

    machines: dict[str, MachineConfig] = Field(default_factory=dict, validate_default=True)
    groups: dict[str, list[str]] = Field(default_factory=dict)
    storage_roots: dict[str, StorageRootConfig] = Field(default_factory=dict)

    @field_validator("machines", mode="before")
    @classmethod
    def _prepare_machines(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        machines = {name: {} if machine is None else machine for name, machine in value.items()}
        local = machines.get(LOCAL_MACHINE, {})
        if isinstance(local, dict):
            local = {"kind": "local", "allow_private": True, "ephemeral": False, **local}
        machines = {**machines, LOCAL_MACHINE: local}
        for name, machine in machines.items():
            try:
                MachineConfig.model_validate(machine)
            except ConfigError as exc:  # say which machine breaks the rule
                raise ConfigError(exc.code, exc.cause, origin=f"machines.{name}.{exc.origin}", hint=exc.hint) from None
            except ValidationError:
                pass  # reported by the validation of the field, with its full location
        return machines

    @model_validator(mode="after")
    def _check_names(self) -> InventoryConfig:
        _check_ids(self.machines, "machine name")
        _check_ids(self.groups, "group name")
        _check_ids(self.storage_roots, "storage root name")
        if self.machines[LOCAL_MACHINE].kind != "local":
            raise ValueError("The machine 'local' is this computer: it must have kind: local.")
        both = sorted(set(self.machines) & set(self.all_groups()))
        if both:
            raise ValueError(f"These names are both a machine and a group: {', '.join(both)}.")
        for group, members in self.groups.items():
            unknown = sorted(set(members) - set(self.machines))
            if unknown:
                raise ValueError(f"Group '{group}' has unknown machine(s): {', '.join(unknown)}.")
        colab_names = {"colab", *(name.lower() for name, machine in self.machines.items() if machine.is_colab)}
        self.storage_roots = {
            name: _ephemeral_root(root, f"storage_roots.{name}") if name.lower() in colab_names else root
            for name, root in self.storage_roots.items()
        }
        self.save_roots()
        return self

    def all_groups(self) -> dict[str, tuple[str, ...]]:
        """Return the machines of each group, declared under ``groups:`` or by the machines themselves."""
        names = [*self.groups, *(group for machine in self.machines.values() for group in machine.groups)]
        return {
            group: tuple(
                name for name, machine in self.machines.items() if group in machine.groups or name in self.groups.get(group, ())
            )
            for group in dict.fromkeys(names)
        }

    def save_roots(self) -> dict[str, StorageRootConfig]:
        """Return the roots that ``save:`` can name. This computer writes them, so roots of workers are left out.

        Those of Colab are here, marked as ephemeral, so that saving there fails with the right reason.
        """
        colab = {
            name: root for machine in self.machines.values() if machine.is_colab for name, root in machine.storage_roots.items()
        }
        roots = dict(self.storage_roots)
        for machine_name, machine in self.machines.items():
            if machine.kind == "local":
                roots = merge_storage_roots(roots, machine.storage_roots, origin=f"machines.{machine_name}.storage_roots")
        return {**colab, **roots}

    def remote_roots(self) -> dict[str, str]:
        """Return the roots that only exist on a worker, with the name of that worker."""
        reachable = self.save_roots()
        return {
            root: name
            for name, machine in self.machines.items()
            if machine.kind == "worker"
            for root in machine.storage_roots
            if root not in reachable
        }


def merge_storage_roots(
    first: Mapping[str, StorageRootConfig], second: Mapping[str, StorageRootConfig], *, origin: str
) -> dict[str, StorageRootConfig]:
    """Join two sets of roots. The same name with other settings is an error: it could hide ``allow_private: false``."""
    for name, root in second.items():
        if name in first and first[name] != root:
            raise ConfigError(
                code="YAM-CFG-015",
                origin=f"{origin}.{name}",
                cause=f"Storage root '{name}' is defined twice with different settings.",
                hint="Define it only in one place, or give one of them another name.",
            )
    return {**first, **second}


def _check_secrets(value: Any, origin: str = "") -> None:
    """Reject anything that looks like a password or token. No field of an inventory takes one."""
    if isinstance(value, dict):
        for key, item in value.items():
            where = f"{origin}.{key}" if origin else str(key)
            if _SECRET_KEY_RE.search(str(key)) and item is not None and not isinstance(item, dict | list):
                raise _secret_error(where)
            _check_secrets(item, where)
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _check_secrets(item, f"{origin}[{idx}]")
    elif isinstance(value, str) and any(pattern.search(value) for pattern in _SECRET_VALUE_RES):
        raise _secret_error(origin)


def _secret_error(origin: str) -> ConfigError:
    return ConfigError(
        code="YAM-CFG-003",
        origin=origin,
        cause="This looks like a password or token, and an inventory cannot hold any.",
        hint="Remove it from inventory.yml. Keep secrets in environment variables of the machine that uses them.",
    )


def load_inventory(path: str | Path) -> InventoryConfig:
    """Read a private ``inventory.yml``: UTF-8 YAML with ``${VAR}`` placeholders and no secrets."""
    try:
        raw = read_config_file(path)
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(
            code="YAM-CFG-005",
            origin=str(path),
            cause=f"Could not read the inventory as UTF-8 text: {type(exc).__name__}.",
            hint="Pass the path of a YAML file saved as UTF-8.",
        ) from None
    _check_secrets(raw)
    expanded = expand_env_vars(raw)
    _check_secrets(expanded)  # a placeholder may bring a secret too
    return validate_settings(InventoryConfig, {k: v for k, v in expanded.items() if not str(k).startswith("x-")})


def _named_machines(inventory: InventoryConfig, name: str) -> tuple[str, ...] | None:
    return (name,) if name in inventory.machines else inventory.all_groups().get(name)


def _known_names(inventory: InventoryConfig) -> str:
    groups = ", ".join(sorted(inventory.all_groups())) or "none"
    return f"Machines: {', '.join(sorted(inventory.machines))}. Groups: {groups}."


def select_machines(inventory: InventoryConfig, limit: str | None = None) -> tuple[str, ...]:
    """Return the machines allowed by ``--limit``, a list of machines or groups separated by commas."""
    if limit is None:
        return tuple(inventory.machines)
    selectors = [part.strip() for part in limit.split(",") if part.strip()]
    if not selectors:
        raise _target_error("--limit", "The limit is empty.", _known_names(inventory))
    allowed: set[str] = set()
    for selector in selectors:
        found = _named_machines(inventory, selector)
        if found is None:
            raise _target_error("--limit", f"Unknown machine or group '{selector}'.", _known_names(inventory))
        allowed.update(found)
    if not allowed:
        raise _target_error("--limit", f"No machine matches the limit '{limit}'.", _known_names(inventory))
    return tuple(name for name in inventory.machines if name in allowed)


def machine_library_version(machine: MachineConfig, library: str) -> str | None:
    """Return the ``major.minor`` of a library on a machine, or None if it is unknown."""
    declared = machine.capabilities.library_versions.get(_normalized(library))
    if declared:
        return _version_line(declared)
    return _major_minor(library) if machine.kind == "local" else None


def machine_problems(
    machine: MachineConfig,
    required_extras: Collection[str] = (),
    required_versions: Mapping[str, str] | None = None,
    requires_gpu: bool = False,
) -> list[str]:
    """Say why a machine cannot run a job, from what it declares or its worker reports."""
    problems = []
    missing = machine.capabilities.missing_extras(required_extras)
    if missing:
        problems.append(f"missing extra(s) {', '.join(missing)}")
    if requires_gpu and "gpu" in machine.capabilities.model_fields_set and not machine.capabilities.gpu:
        problems.append("has no GPU, and the workflow asks for `device: cuda`")
    for library, version in (required_versions or {}).items():
        found = machine_library_version(machine, library)
        if found is not None and found != _version_line(version):
            problems.append(f"has {library} {found}, but the model needs {_version_line(version)}")
    return problems


def compatibility_warnings(
    inventory: InventoryConfig, name: str, required_extras: Collection[str], required_versions: Mapping[str, str]
) -> list[str]:
    """Say what cannot be checked on a machine because its capabilities do not declare it."""
    machine = inventory.machines[name]
    if machine.kind == "local":
        return []
    warnings = []
    if required_extras and machine.capabilities.missing_extras(required_extras) is None:
        warnings.append(f"Machine '{name}' does not declare capabilities.extras; needed: {', '.join(required_extras)}.")
    for library, version in required_versions.items():
        if machine_library_version(machine, library) is None:
            warnings.append(f"Machine '{name}' does not declare the version of {library}; needed: {version}.")
    return warnings


def resolve_target_machines(
    inventory: InventoryConfig,
    runs_on: str,
    *,
    limit: str | None = None,
    private: bool = False,
    required_extras: Collection[str] = (),
    required_versions: Mapping[str, str] | None = None,
    requires_gpu: bool = False,
    origin: str = "runs_on",
) -> tuple[str, ...]:
    """Return the machines that may run a job, in the order of the inventory, or explain why there is none."""
    named = _named_machines(inventory, runs_on)
    if named is None:
        raise _target_error(origin, f"Unknown machine or group '{runs_on}'.", _known_names(inventory))
    allowed = set(select_machines(inventory, limit))
    matching = [name for name in named if name in allowed]
    if not matching:
        reason = f" within --limit '{limit}'" if limit is not None and named else ""
        raise _target_error(
            origin, f"No machine matches runs_on '{runs_on}'{reason}.", f"It names: {', '.join(named) or 'no machine'}."
        )
    if private:
        trusted = [name for name in matching if inventory.machines[name].allow_private]
        if not trusted:
            raise ConfigError(
                code="YAM-SEC-001",
                origin=origin,
                cause=f"Blocked sending private data to '{runs_on}': no matching machine has allow_private: true "
                f"({', '.join(matching)}).",
                hint="Run this job on a trusted machine, or set allow_private: true on the machine in inventory.yml. "
                "A worker must also be paired with a token that allows private data.",
            )
        matching = trusted
    problems = {
        name: machine_problems(inventory.machines[name], required_extras, required_versions, requires_gpu) for name in matching
    }
    compatible = tuple(name for name in matching if not problems[name])
    if not compatible:
        details = "; ".join(f"{name}: {', '.join(found)}" for name, found in problems.items())
        raise _target_error(
            origin,
            f"No machine for runs_on '{runs_on}' is compatible with this job. {details}.",
            "Install what is missing and update its capabilities in inventory.yml, or choose another machine.",
        )
    return compatible


def describe_inventory(inventory: InventoryConfig, *, limit: str | None = None) -> dict[str, Any]:
    """Return a JSON-safe description of the machines, groups and roots, and what ``--limit`` selects."""
    selected = select_machines(inventory, limit)
    return {
        "machines": {
            name: {**machine.model_dump(mode="json"), "selected": name in selected}
            for name, machine in inventory.machines.items()
        },
        "groups": {name: list(members) for name, members in inventory.all_groups().items()},
        "storage_roots": {name: root.model_dump(mode="json") for name, root in inventory.storage_roots.items()},
        "limit": limit,
        "selected_machines": list(selected),
    }
