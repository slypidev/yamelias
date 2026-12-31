"""HTTP server of the web monitor: who may ask, what may be asked, and how the answer is sent."""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import secrets
import shutil
import socket
import sys
import threading
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from socketserver import TCPServer
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

from yamelias.cli.hub import DEFAULT_LEASE_SECONDS, MAX_UPLOAD_BYTES, HubError
from yamelias.cli.step_command import json_text
from yamelias.cli.web_state import MAX_COLAB_UPLOAD_BYTES, MonitorState, WebError
from yamelias.cli.workflow_runner import load_workflow_for_inventory
from yamelias.core.errors import ConfigError, StepExecutionError, YameliasError
from yamelias.core.inventory import load_inventory
from yamelias.core.workflow_editor import WorkflowConflictError, WorkflowSecurityError

DEFAULT_PORT = 8765
DEFAULT_EXPERIMENTS_DIR = "experiments"
MAX_BODY_BYTES = 64 * 1024
# The editor sends a whole workflow.
MAX_EDITOR_BODY_BYTES = 256 * 1024
# Workers list the files they already have.
MAX_WORKER_BODY_BYTES = 1024 * 1024
# A refused upload up to this size is read to the end, so that the worker gets the reason and not a broken connection.
MAX_DRAIN_BYTES = 16 * 1024 * 1024
# Anybody on the network can try tokens, so a short one is refused there.
MIN_LAN_TOKEN = 16
HEARTBEAT_SECONDS = 5.0

JSON_TYPE = frozenset({"application/json"})
# A form cannot send these, so a page of another site needs a permission that this server never gives.
ARCHIVE_TYPES = frozenset({"application/gzip", "application/x-gzip", "application/zip", "application/octet-stream"})

ASSETS = {
    "app.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "editor.css": "text/css; charset=utf-8",
    "editor.js": "text/javascript; charset=utf-8",
}
PAGE_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
    "frame-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
REPORT_CSP = (
    "sandbox allow-scripts; default-src 'none'; "
    "script-src 'unsafe-inline' 'unsafe-eval' https://cdn.plot.ly https://cdn.jsdelivr.net https://d3js.org/d3.v5.js; "
    "style-src 'unsafe-inline' https://cdn.jsdelivr.net; img-src data: blob:; "
    "font-src data: https://cdn.jsdelivr.net; connect-src 'none';"
)


def is_loopback(host: str) -> bool:
    """Return True when only this machine can reach ``host``."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class ServeConfig:
    """Checked settings of `yamelias serve`."""

    host: str
    port: int
    allow_lan: bool
    experiments_dir: Path
    workflow_path: Path | None = None
    workflow_name: str | None = None
    inventory_path: Path | None = None
    lease_seconds: float = DEFAULT_LEASE_SECONDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "allow_lan": self.allow_lan,
            "loopback_only": is_loopback(self.host),
            "experiments_dir": str(self.experiments_dir),
            "experiments_dir_exists": self.experiments_dir.is_dir(),
            "workflow": self.workflow_name,
            "workflow_path": str(self.workflow_path) if self.workflow_path else None,
            "inventory": str(self.inventory_path) if self.inventory_path else None,
            "lease_seconds": self.lease_seconds,
        }


def _resolve_experiments_dir(given: str | None, from_workflow: str | None) -> Path:
    path = Path(given or from_workflow or DEFAULT_EXPERIMENTS_DIR).resolve()
    if given and from_workflow and path != Path(from_workflow).resolve():
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--experiments-dir",
            cause=f"The workflow writes its runs to '{Path(from_workflow).resolve()}', not to '{path}'.",
            hint="Leave out --experiments-dir, or change `runtime.experiments_dir` in the workflow.",
        )
    if path.exists() and not path.is_dir():
        raise ConfigError(code="YAM-CFG-006", origin="--experiments-dir", cause=f"'{path}' is not a folder.")
    if given and not from_workflow and not path.exists():
        raise ConfigError(code="YAM-CFG-006", origin="--experiments-dir", cause=f"Folder not found: {path}")
    return path


def resolve_serve_config(
    workflow_path: str | None = None,
    *,
    experiments_dir: str | None = None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    token: str | None = None,
    allow_lan: bool = False,
    inventory: str | None = None,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
) -> ServeConfig:
    """Check every setting without opening a port."""
    host = host.strip()
    if not is_loopback(host):
        if not allow_lan:
            raise ConfigError(
                code="YAM-SEC-001",
                stage="serve",
                origin="--host",
                cause=f"'{host}' can be reached from other machines, and this server can run local processes.",
                hint="Use 127.0.0.1, or add --allow-lan on a network you trust.",
            )
        if not host:
            raise ConfigError(code="YAM-CFG-012", origin="--host", cause="The host cannot be empty.", hint="Use 0.0.0.0 for every network.")
    if token is not None:
        shortest = 1 if is_loopback(host) else MIN_LAN_TOKEN
        if len(token.strip()) < shortest:
            raise ConfigError(
                code="YAM-SEC-001",
                stage="serve",
                origin="--token",
                cause=f"The token needs at least {shortest} character(s) for this host.",
                hint="Leave out --token to get a random one.",
            )
    machines = load_inventory(inventory) if inventory else None
    wf = load_workflow_for_inventory(workflow_path, machines) if workflow_path else None
    folder = _resolve_experiments_dir(experiments_dir, wf.config.runtime.experiments_dir if wf else None)
    return ServeConfig(
        host=host,
        port=port,
        allow_lan=allow_lan,
        experiments_dir=folder,
        workflow_path=Path(workflow_path).resolve() if workflow_path else None,
        workflow_name=wf.name if wf else None,
        inventory_path=Path(inventory).resolve() if inventory else None,
        lease_seconds=lease_seconds,
    )


def _host_name(netloc: str, port: int) -> str | None:
    """Return the host of a ``host:port`` pair if the port is ours. Browsers leave out port 80."""
    try:
        parts = urlsplit(f"//{netloc}")
        if parts.username is not None or (parts.port or 80) != port:
            return None
        return parts.hostname
    except ValueError:
        return None


class MonitorServer(ThreadingHTTPServer):
    """Threaded server that owns the secrets and the runs it started."""

    daemon_threads = True
    # On Windows this option would let another program take the same port.
    allow_reuse_address = os.name != "nt"

    def __init__(self, config: ServeConfig, *, token: str | None = None) -> None:
        self.config = config
        self.token = token or secrets.token_urlsafe(32)
        # The cookie holds another secret, so that the token itself is not kept in the browser.
        self.session = secrets.token_urlsafe(32)
        self.closing = threading.Event()
        self.heartbeat = HEARTBEAT_SECONDS
        self.state = MonitorState(
            config.experiments_dir,
            config.workflow_path,
            config.workflow_name,
            inventory_path=config.inventory_path,
            lease_seconds=config.lease_seconds,
        )
        host = "127.0.0.1" if config.host.lower() == "localhost" else config.host
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        try:
            super().__init__((host, config.port), _Handler)
        except OSError as exc:
            raise StepExecutionError(
                code="YAM-RUN-000",
                stage="serve",
                origin=f"{config.host}:{config.port}",
                cause=f"Could not open the port: {exc}",
                hint="Another program may be using it. Try another --port.",
            ) from exc

    def server_bind(self) -> None:
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        # Skip HTTPServer.server_bind: it looks up the machine name, which can take seconds.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = str(self.server_address[0]), int(self.server_address[1])

    @property
    def url(self) -> str:
        host = self.server_name
        if ipaddress.ip_address(host).is_unspecified:
            host = "::1" if ":" in host else "127.0.0.1"
        return f"http://[{host}]:{self.server_port}" if ":" in host else f"http://{host}:{self.server_port}"

    @property
    def login_url(self) -> str:
        return f"{self.url}/?token={quote(self.token, safe='')}"

    @property
    def cookie_name(self) -> str:
        # Cookies are shared by every port of a host.
        return f"yamelias_session_{self.server_port}"

    def accepts_host(self, netloc: str) -> bool:
        """Accept only our own names. A hostile domain that points to this machine is refused."""
        name = _host_name(netloc, self.server_port)
        if name is None:
            return False
        if is_loopback(self.config.host):
            return is_loopback(name)
        if name in {self.config.host.lower(), "localhost", socket.gethostname().lower()}:
            return True
        try:
            ipaddress.ip_address(name)
        except ValueError:
            return False
        return True

    def accepts_origin(self, origin: str, host: str) -> bool:
        """Accept a page served by this server, given its ``Origin`` or ``Referer``."""
        parts = urlsplit(origin)
        if parts.scheme != "http":
            return False
        if parts.netloc.lower() == host.lower():
            return True
        return is_loopback(self.config.host) and is_loopback(_host_name(parts.netloc, self.server_port) or "")

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], ConnectionError | TimeoutError):
            super().handle_error(request, client_address)

    def close(self) -> None:
        """Cancel the runs started here, end the open streams and free the port."""
        self.closing.set()
        self.state.close()
        self.server_close()


class _Handler(BaseHTTPRequestHandler):
    server: MonitorServer
    timeout = 30

    def version_string(self) -> str:
        return "yamelias"

    def log_message(self, format: str, *args: Any) -> None:
        """Log nothing: the first request carries the token in its address."""

    # Sending

    def _send(self, status: int, body: bytes, content_type: str, headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        defaults = {
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "same-origin",
            "Cross-Origin-Resource-Policy": "same-origin",
        }
        for name, value in (defaults | (headers or {})).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        self._send(status, json_text(payload).encode("utf-8"), "application/json; charset=utf-8", headers)

    def _send_page(self, status: int = 200) -> None:
        body = files("yamelias.cli.web_assets").joinpath("index.html").read_bytes()
        self._send(status, body, "text/html; charset=utf-8", {"Content-Security-Policy": PAGE_CSP, "X-Frame-Options": "DENY"})

    def _session_cookie(self) -> str:
        return f"{self.server.cookie_name}={self.server.session}; HttpOnly; SameSite=Strict; Path=/"

    # Guards

    def _token_matches(self, given: str) -> bool:
        return hmac.compare_digest(given.encode("utf-8", "surrogatepass"), self.server.token.encode("utf-8"))

    def _bearer(self) -> str | None:
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        return given.strip() if scheme.lower() == "bearer" else None

    def _has_bearer(self) -> bool:
        given = self._bearer()
        return given is not None and self._token_matches(given)

    def _has_session(self) -> bool:
        try:
            morsel = SimpleCookie(self.headers.get("Cookie", "")).get(self.server.cookie_name)
        except CookieError:
            return False
        return morsel is not None and hmac.compare_digest(morsel.value.encode("utf-8"), self.server.session.encode("utf-8"))

    def _require_login(self) -> None:
        if not (self._has_bearer() or self._has_session()):
            if self.server.state.hub.is_worker_token(self._bearer() or ""):
                raise WebError(403, "YAM-SEC-002", "The token of a worker only lets it run jobs.", hint="Use the token of the server.")
            raise WebError(
                401, "YAM-SEC-002", "Sign in first.", hint="Send `Authorization: Bearer <token>`, or open the link that the server printed."
            )

    def _check_source(self) -> None:
        """Refuse requests sent to another name or made by a page of another site."""
        host = self.headers.get("Host", "")
        if not self.server.accepts_host(host):
            raise WebError(403, "YAM-SEC-003", "This server does not answer to that host name.")
        origin = self.headers.get("Origin")
        if origin is not None and not self.server.accepts_origin(origin, host):
            raise WebError(403, "YAM-SEC-003", "Requests from other sites are not allowed.")

    def _check_post(self, kinds: frozenset[str] = JSON_TYPE) -> None:
        """Refuse what a form or a page of another site could send."""
        if self.headers.get("Content-Type", "").partition(";")[0].strip().lower() not in kinds:
            raise WebError(403, "YAM-SEC-003", f"This action needs `Content-Type: {' or '.join(sorted(kinds))}`.")
        if self.headers.get("Origin") is not None:
            return
        referer = self.headers.get("Referer")
        if referer is not None:
            if not self.server.accepts_origin(referer, self.headers.get("Host", "")):
                raise WebError(403, "YAM-SEC-003", "Requests from other sites are not allowed.")
        elif self._has_session() and not self._has_bearer():
            # Browsers always tell where an action comes from.
            raise WebError(403, "YAM-SEC-003", "Actions with a session cookie need an `Origin` or `Referer` header.")

    # Reading requests

    def _body_length(self, limit: int) -> int:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or self.headers.get("Transfer-Encoding"):
            raise WebError(400, "YAM-CFG-012", "The request needs a valid Content-Length.")
        if length > limit:
            raise WebError(413, "YAM-CFG-012", "The request is too large.")
        return length

    def _read_body(self, limit: int = MAX_BODY_BYTES) -> bytes:
        """Read the body before any check, so that a refused client still gets its answer."""
        return self.rfile.read(self._body_length(limit))

    @staticmethod
    def _options(body: bytes, allowed: dict[str, type]) -> dict[str, Any]:
        """Parse a JSON object that may only have the ``allowed`` fields."""
        try:
            data = json.loads(body) if body.strip() else {}
        except (ValueError, RecursionError) as exc:
            raise WebError(400, "YAM-CFG-012", "The request is not valid JSON.") from exc
        if not isinstance(data, dict):
            raise WebError(400, "YAM-CFG-012", "The request must be a JSON object.")
        for name, value in data.items():
            if name not in allowed or not isinstance(value, allowed[name]):
                valid = ", ".join(f"{key} ({kind.__name__})" for key, kind in allowed.items()) or "none"
                raise WebError(400, "YAM-CFG-012", f"Unknown or invalid field '{name}'.", hint=f"Valid fields: {valid}.")
        return data

    def _segments(self) -> list[str]:
        """Split the path first and decode later: an encoded slash stays inside its segment."""
        raw = self.path.partition("?")[0]
        try:
            return [unquote(part, errors="strict") for part in raw.split("/")[1:]]
        except UnicodeDecodeError as exc:
            raise WebError(400, "YAM-CFG-012", "The address is not valid UTF-8.") from exc

    def _query(self) -> dict[str, str]:
        values = parse_qs(self.path.partition("?")[2], keep_blank_values=True, max_num_fields=20)
        return {name: items[-1] for name, items in values.items()}

    # Routes

    def _answer(self, work: Any) -> None:
        try:
            work()
        except (WebError, HubError) as exc:
            self._send_json(exc.http_status, {"status": "error", "error": exc.to_dict()})
        except (WorkflowConflictError, WorkflowSecurityError) as exc:
            status = 409 if isinstance(exc, WorkflowConflictError) else 403
            self._send_json(status, {"status": "error", "error": exc.to_dict()})
        except YameliasError as exc:
            self._send_json(422, {"status": "error", "error": exc.to_dict()})
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as exc:
            error = StepExecutionError(code="YAM-RUN-000", stage="serve", cause=f"{type(exc).__name__}: {exc}")
            self._send_json(500, {"status": "error", "error": error.to_dict()})

    def do_GET(self) -> None:
        self._answer(self._get)

    def do_POST(self) -> None:
        self._answer(self._post)

    def _refuse_method(self) -> None:
        def refuse() -> None:
            self._check_source()
            raise WebError(405, "YAM-CFG-012", "Only GET and POST are supported.")

        self._answer(refuse)

    do_HEAD = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _refuse_method

    def _get(self) -> None:
        self._check_source()
        match self._segments():
            case [""]:
                self._home()
            case ["assets", name] if name in ASSETS:
                self._send(200, files("yamelias.cli.web_assets").joinpath(name).read_bytes(), ASSETS[name])
            case ["api", "worker", "blobs", sha256]:
                self._send_blob(sha256)
            case ["api", *rest]:
                self._require_login()
                self._get_api(rest)
            case ["reports", workflow, run_id, *path]:
                self._require_login()
                self._send_report(self.server.state.report_path(workflow, run_id, path))
            case ["reports", *_]:
                self._require_login()
                raise WebError(404, "YAM-CFG-012", "Unknown address.")
            case _:
                raise WebError(404, "YAM-CFG-012", "Unknown address.")

    def _home(self) -> None:
        """Send the page, which holds no data. A link with the right token also signs in."""
        given = self._query().get("token")
        if given is None:
            self._send_page()
        elif self._token_matches(given):
            headers = {"Location": "/", "Set-Cookie": self._session_cookie(), "Referrer-Policy": "no-referrer"}
            self._send(302, b"", "text/plain; charset=utf-8", headers)
        else:
            self._send_page(401)

    def _get_api(self, rest: list[str]) -> None:
        state = self.server.state
        match rest:
            case ["overview"]:
                self._send_json(200, {"status": "ok", **state.overview()})
            case ["workers"]:
                self._send_json(200, {"status": "ok", "workers": state.hub.list_workers()})
            case ["workflow"]:
                query = self._query()
                if ("workflow" in query) != ("run_id" in query):
                    raise WebError(400, "YAM-CFG-012", "Give both `workflow` and `run_id`, or neither.")
                self._send_json(200, {"status": "ok", "workflow": state.graph(query.get("workflow"), query.get("run_id"))})
            case ["editor", "catalog"]:
                self._send_json(200, {"status": "ok", **state.editor_catalog()})
            case ["editor", "workflow"]:
                self._send_json(200, {"status": "ok", **state.editor_document()})
            case ["runs", workflow, run_id]:
                self._send_json(200, {"status": "ok", "run": state.run_detail(workflow, run_id)})
            case ["runs", workflow, run_id, "stream"]:
                self._stream(workflow, run_id)
            case ["runs", workflow, run_id, "jobs", *job, "logs"] if job:
                self._send_json(200, {"status": "ok", **state.job_logs(workflow, run_id, "/".join(job))})
            case ["runs", workflow, run_id, "jobs", *job, "colab-bundle"] if job:
                self._send_file(state.colab_bundle(workflow, run_id, "/".join(job)))
            case _:
                raise WebError(404, "YAM-CFG-012", "Unknown address.")

    def _post(self) -> None:
        segments = self._segments()
        match segments:
            case ["api", "runs", workflow, run_id, "jobs", *job, "colab-results"] if job:
                self._receive_colab_results(workflow, run_id, "/".join(job))
                return
        if segments[:2] == ["api", "worker"]:
            self._post_worker(segments[2:])
            return
        if segments[:2] == ["api", "editor"]:
            self._post_editor(segments[2:])
            return
        body = self._read_body()
        self._check_source()
        self._check_post()
        state = self.server.state
        match segments:
            case ["api", "workers", *rest]:
                self._require_login()
                self._send_json(200, {"status": "ok", **self._manage_workers(rest, body)})
            case ["api", "auth", "login"]:
                if not self._token_matches(self._options(body, {"token": str}).get("token", "")):
                    raise WebError(401, "YAM-SEC-002", "That token is not correct.", hint="Copy it from the terminal where the server runs.")
                self._send_json(200, {"status": "ok"}, {"Set-Cookie": self._session_cookie()})
            case ["api", "workflows", "run"]:
                self._require_login()
                self._send_json(202, {"status": "ok", **state.start_run(**self._options(body, {"use_cache": bool}))})
            case ["api", "runs", workflow, run_id, "cancel"]:
                self._require_login()
                self._options(body, {})
                self._send_json(200, {"status": "ok", **state.cancel_run(workflow, run_id)})
            case ["api", "runs", workflow, run_id, "resume"]:
                self._require_login()
                self._send_json(202, {"status": "ok", **state.resume_run(workflow, run_id, **self._options(body, {"force": bool}))})
            case _:
                self._require_login()
                raise WebError(404, "YAM-CFG-012", "Unknown address.")

    def _post_editor(self, rest: list[str]) -> None:
        try:
            body = self._read_body(MAX_EDITOR_BODY_BYTES)
        except WebError:
            self._drain_briefly()
            raise
        self._check_source()
        self._check_post()
        self._require_login()
        state = self.server.state
        change = {"graph": dict, "yaml_text": str}
        match rest:
            case ["validate"]:
                reply = state.editor_validate(**self._options(body, change))
            case ["save"]:
                reply = state.editor_save(**self._options(body, {"base_revision": str, **change, "layout": dict}))
            case ["layout"]:
                reply = state.editor_layout(**self._options(body, {"layout": dict}))
            case _:
                raise WebError(404, "YAM-CFG-012", "Unknown address.")
        self._send_json(200, {"status": "ok", **reply})

    def _manage_workers(self, rest: list[str], body: bytes) -> dict[str, Any]:
        hub = self.server.state.hub
        match rest:
            case ["pair-token"]:
                allowed = {"worker_id": str, "groups": list, "allow_private": bool, "ttl_seconds": int}
                return hub.create_pairing_token(**self._options(body, allowed), inventory=self.server.state.inventory())
            case [worker_id, "rename"]:
                return {"worker": hub.rename(worker_id, self._options(body, {"name": str}).get("name", ""))}
            case [worker_id, "revoke"]:
                self._options(body, {})
                return {"worker": hub.revoke(worker_id)}
            case _:
                raise WebError(404, "YAM-CFG-012", "Unknown address.")

    # Workers. They only have their own token: a session or the token of the server does not work here.

    def _worker_id(self) -> str:
        self._check_source()
        return self.server.state.hub.authenticate(self._bearer() or "")

    def _post_worker(self, rest: list[str]) -> None:
        hub = self.server.state.hub
        match rest:
            case ["jobs", attempt_id, "complete"]:
                self._receive_result(attempt_id)
                return
        body = self._read_body(MAX_WORKER_BODY_BYTES)
        worker_id = "" if rest == ["pair"] else self._worker_id()
        self._check_source()
        self._check_post()
        match rest:
            case ["pair"]:
                given = self._options(body, {"pairing_token": str, "name": str})
                reply = hub.pair(given.get("pairing_token", ""), given.get("name", ""))
            case ["register"]:
                reply = hub.register(worker_id, self._options(body, {"capabilities": dict}).get("capabilities", {}))
            case ["poll"]:
                given = self._options(body, {"capabilities": dict, "blobs": list})
                reply = {"job": hub.poll(worker_id, given.get("capabilities", {}), given.get("blobs", []))}
            case ["heartbeat"]:
                given = self._options(body, {"attempt_id": str, "state": str, "arrived": list})
                arrived = [sha for sha in given.get("arrived", []) if isinstance(sha, str)]
                reply = hub.heartbeat(worker_id, given.get("attempt_id", ""), state=given.get("state", ""), arrived=arrived)
            case _:
                raise WebError(404, "YAM-CFG-012", "Unknown address.")
        self._send_json(200, {"status": "ok", **reply})

    def _drain(self, length: int) -> None:
        """Read a refused upload if it is small, so that the client gets the reason and not a broken connection."""
        if length > MAX_DRAIN_BYTES:
            self.close_connection = True
            return
        while length > 0 and (chunk := self.rfile.read(min(length, 64 * 1024))):
            length -= len(chunk)

    def _drain_briefly(self) -> None:
        """Read what is left of a refused request, without waiting for a client that sends less than it said."""
        self.connection.settimeout(1)
        try:
            self._drain(int(self.headers.get("Content-Length") or 0))
        except (TimeoutError, ValueError):
            self.close_connection = True
        self.connection.settimeout(self.timeout)

    def _receive_colab_results(self, workflow: str, run_id: str, job_id: str) -> None:
        """Check who sends the results and whether a job waits for them before reading them: they can be huge."""
        length = self._body_length(MAX_COLAB_UPLOAD_BYTES)
        state = self.server.state
        try:
            self._check_source()
            self._check_post(ARCHIVE_TYPES)
            self._require_login()
            state.check_colab_results(workflow, run_id, job_id)
        except YameliasError:
            self._drain(length)
            raise
        self._send_json(200, {"status": "ok", **state.import_colab_results(workflow, run_id, job_id, self.rfile, length)})

    def _receive_result(self, attempt_id: str) -> None:
        """Refuse a result that nobody waits for before reading it: it can be huge."""
        hub = self.server.state.hub
        length = self._body_length(MAX_UPLOAD_BYTES)
        try:
            worker_id = self._worker_id()
            hub.check_current(worker_id, attempt_id)
        except (WebError, HubError):
            self._drain(length)
            raise
        sha256 = self.headers.get("X-Yamelias-SHA256", "")
        self._send_json(200, {"status": "ok", **hub.complete(worker_id, attempt_id, self.rfile, length, sha256)})

    def _send_blob(self, sha256: str) -> None:
        with self.server.state.hub.open_blob(self._worker_id(), sha256) as path, path.open("rb") as fh:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(os.fstat(fh.fileno()).st_size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            shutil.copyfileobj(fh, self.wfile, 1024 * 1024)

    def _send_file(self, path: Path) -> None:
        """Send a file for the browser to save, never to show."""
        with path.open("rb") as fh:
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(os.fstat(fh.fileno()).st_size))
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            shutil.copyfileobj(fh, self.wfile, 1024 * 1024)

    def _send_report(self, path: Path) -> None:
        """Send a report that can run its charts but cannot reach this server or its cookies."""
        with path.open("rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", REPORT_CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            shutil.copyfileobj(fh, self.wfile)

    def _stream(self, workflow: str, run_id: str) -> None:
        """Send the events of a run as they are written, until it ends or somebody leaves."""
        poll = 0.25
        follow = self.server.state.follow(workflow, run_id, stopped=self.server.closing.wait, poll=poll)
        item: Any = next(follow)  # errors here still get a normal answer
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        quiet = 0.0
        try:
            while True:
                if item is not None:
                    name, payload = item
                    self.wfile.write(f"event: {name}\ndata: {json_text(payload)}\n\n".encode())
                    quiet = 0.0
                elif (quiet := quiet + poll) >= self.server.heartbeat:
                    # Writing is the only way to notice that the browser has left.
                    self.wfile.write(b": still here\n\n")
                    quiet = 0.0
                self.wfile.flush()
                item = next(follow, StopIteration)
                if item is StopIteration:
                    return
        except (OSError, YameliasError):
            return  # the headers are already sent, so the browser simply connects again
