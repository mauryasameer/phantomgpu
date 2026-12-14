from __future__ import annotations

import base64
import json
import logging
import os
import random
import re
import ssl
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath
from time import monotonic, sleep, time
from typing import Any
from urllib.parse import quote, urlencode, urlsplit
from uuid import uuid4

import requests
import websocket

from phantomgpu.core.errors import ExecutionTimeout, GPUUnavailable, PhantomGPUError, RemoteError
from phantomgpu.core.interfaces import ColabDevice, ComputeProvider, ExecutionEvent, Runtime
from phantomgpu.journal import Journal, JournalEntry

API_BASE = "https://colaboratory.googleapis.com"
CLIENT_AGENT = "phantomgpu"

_AGENT_HEADER = "X-Colab-Client-Agent"
_TOKEN_HEADER = "X-Colab-Runtime-Proxy-Token"
_AUTH_REJECTED = {401, 403}
_RETRYABLE = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 5
_MAX_FILE_SIZE = 100_000_000
_LOGGER = logging.getLogger(__name__)
_ACTIVE_RUNTIME_LIMIT_MESSAGE = (
    "Colab allows only one active runtime on this plan, and one is already running. "
    "See `phantomgpu ps`; stop it with `phantomgpu rm NAME`."
)
_MESSAGE_CREDENTIAL = re.compile(
    r"""(\bBearer\s+["']?|\b(?:X-Colab-Runtime-Proxy-Token|(?:access[_ -]|refresh[_ -])?token|"""
    r"""client[_ -]secret)["']?\s*[:=]\s*["']?)[^\s"',;&}\]]+""",
    re.IGNORECASE,
)


def _remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ExecutionTimeout("Operation exceeded its time limit.")
    return remaining


def _retry_after(response: requests.Response | None, attempt: int) -> float:
    header = response.headers.get("Retry-After") if response is not None else None
    if header:
        if header.isdecimal():
            return float(header)
        try:
            return max(0, parsedate_to_datetime(header).timestamp() - time())
        except (ValueError, OverflowError):
            _LOGGER.debug("Ignoring an invalid Retry-After header.")
    return min(30, 2**attempt) + random.uniform(0, 1)


def _capacity_error(error: dict[str, Any]) -> bool:
    return error.get("status") == "RESOURCE_EXHAUSTED" or error.get("code") == 8


def _active_runtime_limit(error: dict[str, Any]) -> bool:
    details = error.get("details")
    return isinstance(details, list) and any(
        isinstance(detail, dict) and detail.get("reason") == "TOO_MANY_ACTIVE_RUNTIMES" for detail in details
    )


def _http_error(response: requests.Response) -> dict[str, Any]:
    if response.status_code < 400:
        return {}
    try:
        data = response.json()
    except requests.exceptions.JSONDecodeError:
        return {}
    error = data.get("error") if isinstance(data, dict) else None
    return error if isinstance(error, dict) else {}


def _create_capacity_error(status: int, error: dict[str, Any]) -> bool:
    return status == 429 or _capacity_error(error)


def _request(
    send: Callable[..., requests.Response],
    method: str,
    url: str,
    *,
    deadline: float | None = None,
    timeout: float = 30,
    creating: bool = False,
    **kwargs: Any,
) -> requests.Response:
    response = None
    for attempt in range(_MAX_ATTEMPTS):
        if attempt:
            delay = _retry_after(response, attempt - 1)
            sleep(delay if deadline is None else min(delay, _remaining(deadline)))
        request_timeout = timeout if deadline is None else min(timeout, _remaining(deadline))
        try:
            response = send(method, url, timeout=request_timeout, allow_redirects=False, **kwargs)
        except (requests.ConnectionError, requests.Timeout):
            response = None
        except requests.RequestException:
            raise PhantomGPUError(f"Colab {method} request failed.") from None
        else:
            if response.status_code not in _RETRYABLE:
                return response
            if creating:
                error = _http_error(response)
                if _active_runtime_limit(error) or (
                    method == "POST" and _create_capacity_error(response.status_code, error)
                ):
                    return response

    if response is not None:
        return response
    if deadline is not None:
        _remaining(deadline)
    raise PhantomGPUError(f"Colab {method} request failed after {_MAX_ATTEMPTS} attempts.")


def _check_response(response: requests.Response) -> None:
    if not 200 <= response.status_code < 300:
        raise PhantomGPUError(f"Colab {response.request.method} request failed (HTTP {response.status_code}).")


class ColabProvider(ComputeProvider):
    def __init__(self, session: requests.Session, journal: Journal, *, api_base: str = API_BASE) -> None:
        self._session = session
        self._journal = journal
        self._api_base = api_base.rstrip("/")

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        return _request(
            self._session.request, method, self._api_base + path, headers={_AGENT_HEADER: CLIENT_AGENT}, **kwargs
        )

    def _get(self, path: str, **kwargs: Any) -> dict[str, Any]:
        response = self._request("GET", path, **kwargs)
        _check_response(response)
        return response.json()

    def accelerators(self) -> list[str]:
        specs = self._get("/v1beta/runtimespecs").get("runtimeSpecs", [])
        eligible_gpus = (
            spec["key"]["accelerator"]
            for spec in specs
            if spec.get("eligible") and spec["key"]["variant"] == "VARIANT_GPU"
        )
        return list(dict.fromkeys(eligible_gpus))

    def list_runtimes(self) -> list[str]:
        return [runtime["name"] for runtime in self._get("/v1beta/runtimes").get("runtimes", [])]

    def _delete(self, name: str) -> None:
        response = self._request("DELETE", f"/v1beta/{name}")
        if response.status_code != 404:
            _check_response(response)

    def delete_runtime(self, name: str) -> None:
        self._delete(name)
        self._journal.remove_name(name)

    def _operation_error_message(self, message: str, response: requests.Response) -> str:
        credentials = getattr(self._session, "credentials", None)
        authorization = response.request.headers.get("Authorization", "")
        message = _MESSAGE_CREDENTIAL.sub(r"\1[redacted]", message)
        for secret in (
            authorization.partition(" ")[2].strip(),
            response.request.headers.get(_TOKEN_HEADER),
            getattr(credentials, "token", None),
            getattr(credentials, "refresh_token", None),
            getattr(credentials, "client_secret", None),
        ):
            if secret:
                message = message.replace(secret, "[redacted]")
        return message

    def runtime(
        self,
        device: str | ColabDevice,
        *,
        shape: str = "SHAPE_STANDARD",
        create_timeout: float = 300,
        mode: str = "attached",
    ) -> ColabRuntime:
        accelerator = (device.accelerator if isinstance(device, ColabDevice) else device).upper()
        eligible = self.accelerators()
        available = ", ".join(eligible)
        if accelerator not in eligible:
            raise GPUUnavailable(f"{accelerator} is not available on your plan; available: {available}")

        existing = set(self.list_runtimes())
        deadline = monotonic() + create_timeout
        _remaining(deadline)
        request_id = str(uuid4())
        self._journal.add(
            JournalEntry(request_id=request_id, accelerator=accelerator, created_at=time(), pid=os.getpid(), mode=mode)
        )
        operation = name = None
        rejected = False
        try:
            response = self._request(
                "POST",
                "/v1beta/runtimes",
                params={"requestId": request_id},
                json={"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": accelerator, "shape": shape}},
                creating=True,
                deadline=deadline,
            )
            while True:
                error = _http_error(response)
                if _active_runtime_limit(error):
                    rejected = True
                    raise GPUUnavailable(_ACTIVE_RUNTIME_LIMIT_MESSAGE)
                if operation is None:
                    if _create_capacity_error(response.status_code, error):
                        rejected = True
                        raise GPUUnavailable(f"No capacity for {accelerator}; available: {available}")
                    rejected = 400 <= response.status_code < 500
                _check_response(response)
                result = response.json()
                if operation is None:
                    operation = result["name"]
                    self._journal.update(request_id, operation=operation)
                if result.get("done"):
                    break
                response = self._request(
                    "GET", f"/v1/{operation}:wait", params={"timeout": "60s"}, deadline=deadline, timeout=65,
                    creating=True,
                )
            if error := result.get("error"):
                if _active_runtime_limit(error):
                    rejected = True
                    raise GPUUnavailable(_ACTIVE_RUNTIME_LIMIT_MESSAGE)
                name = (result.get("metadata") or {}).get("runtime")
                rejected = name is None
                if _capacity_error(error):
                    raise GPUUnavailable(f"No capacity for {accelerator}; available: {available}")
                if message := error.get("message"):
                    raise PhantomGPUError(self._operation_error_message(message, response))
                raise PhantomGPUError(f"Colab could not create a {accelerator} runtime.")

            runtime = result["response"]
            name = runtime["name"]
            self._journal.update(request_id, name=name)
            return ColabRuntime(self, name, runtime["connectionInfo"])
        except BaseException:
            # Interrupts can arrive while a create request is still being processed.
            if rejected:
                self._journal.remove(request_id)
            else:
                self._cleanup_creation(request_id, existing, operation, name)
            raise

    def _cleanup_creation(self, request_id: str, existing: set[str], operation: str | None, name: str | None) -> None:
        try:
            if name is None and operation is not None:
                details = self._get(f"/v1/{operation}")
                name = (details.get("metadata") or {}).get("runtime") or (details.get("response") or {}).get("name")
            if name is None:
                new_names = set(self.list_runtimes()) - existing
                if len(new_names) == 1:
                    name = new_names.pop()
            if name is not None:
                try:
                    self._journal.update(request_id, name=name)
                except Exception:
                    _LOGGER.debug("Could not journal the Colab runtime name for request %s.", request_id)
                finally:
                    self._delete(name)
                    self._journal.remove(request_id)
                return
        except Exception:
            _LOGGER.debug("Could not complete Colab runtime cleanup for request %s.", request_id)
        _LOGGER.warning("Colab runtime cleanup is unresolved for request %s; use rm --orphans.", request_id)


def _check_file_size(size: int) -> None:
    if size > _MAX_FILE_SIZE:
        raise ValueError(
            "Colab file transfers are limited to 100 MB; pull large data inside the runtime (e.g. Hugging Face Hub)"
        )


class ColabRuntime(Runtime):
    def __init__(self, provider: ColabProvider, name: str, connection_info: dict[str, str]) -> None:
        self._provider = provider
        self.name = name
        self._connection_info = connection_info
        self._session_id = str(uuid4())
        self._kernel_id: str | None = None
        self._socket: websocket.WebSocket | None = None
        self._closed = False

    def _refresh_connection(self, *, deadline: float | None = None) -> None:
        self._connection_info = self._provider._get(f"/v1beta/{self.name}", deadline=deadline)["connectionInfo"]

    def _connection(self, *, deadline: float | None = None, refresh: bool = False) -> tuple[str, dict[str, str]]:
        if not refresh:
            # Python 3.10 accepts fractional seconds with three or six digits.
            expires = re.sub(
                r"\.(\d+)", lambda match: "." + match[1][:6].ljust(6, "0"), self._connection_info["expireTime"]
            ).replace("Z", "+00:00")
            refresh = datetime.fromisoformat(expires).timestamp() - time() < 300
        if refresh:
            self._refresh_connection(deadline=deadline)
        info = self._connection_info
        return info["url"].rstrip("/"), {
            _TOKEN_HEADER: info["token"],
            _AGENT_HEADER: CLIENT_AGENT,
        }

    def connection(self) -> tuple[str, dict[str, str]]:
        return self._connection()

    def _request(self, method: str, path: str, *, deadline: float | None = None, **kwargs: Any) -> requests.Response:
        # The Jupyter host receives only the runtime proxy credential.
        base, headers = self._connection(deadline=deadline)
        response = _request(requests.request, method, base + path, headers=headers, deadline=deadline, **kwargs)
        if response.status_code in _AUTH_REJECTED:
            base, headers = self._connection(deadline=deadline, refresh=True)
            response = _request(requests.request, method, base + path, headers=headers, deadline=deadline, **kwargs)
        return response

    def upload(self, local: str | Path, remote: str) -> None:
        source = Path(local)
        _check_file_size(source.stat().st_size)
        data = source.read_bytes()
        _check_file_size(len(data))
        path = PurePosixPath(remote.lstrip("/"))
        for parent in reversed(path.parents[:-1]):
            endpoint = f"/api/contents/{quote(parent.as_posix())}"
            response = self._request("PUT", endpoint, json={"type": "directory"})
            _check_response(response)
        response = self._request(
            "PUT",
            f"/api/contents/{quote(path.as_posix())}",
            json={
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(data).decode("ascii"),
            },
        )
        _check_response(response)

    def download(self, remote: str, local: str | Path) -> None:
        response = self._request(
            "GET", f"/api/contents/{quote(remote.lstrip('/'))}", params={"format": "base64", "type": "file"}
        )
        _check_response(response)
        data = base64.b64decode(response.json()["content"])
        _check_file_size(len(data))
        destination = Path(local)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)

    def _open_socket(self, deadline: float, *, reconnect: bool) -> websocket.WebSocket:
        base, headers = self._connection(deadline=deadline, refresh=reconnect)
        may_refresh = True
        while True:
            url = urlsplit(base)
            scheme = {"https": "wss", "http": "ws"}[url.scheme]
            query = urlencode({"session_id": self._session_id})
            endpoint = f"{scheme}://{url.netloc}{url.path}/api/kernels/{self._kernel_id}/channels?{query}"
            try:
                return websocket.create_connection(
                    endpoint,
                    header=headers,
                    suppress_origin=True,
                    timeout=min(30, _remaining(deadline)),
                    redirect_limit=0,
                )
            except websocket.WebSocketBadStatusException as failure:
                if failure.status_code not in _AUTH_REJECTED or not may_refresh:
                    raise PhantomGPUError(f"Colab kernel connection failed (HTTP {failure.status_code}).") from None
                may_refresh = False
                base, headers = self._connection(deadline=deadline, refresh=True)

    def _message(self, kind: str, content: dict[str, Any]) -> dict[str, Any]:
        return {
            "header": {
                "msg_id": str(uuid4()),
                "msg_type": kind,
                "session": self._session_id,
                "username": CLIENT_AGENT,
                "date": datetime.now(timezone.utc).isoformat(),
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": content,
            "channel": "shell",
            "buffers": [],
        }

    def _receive(self, socket: websocket.WebSocket, message_id: str, deadline: float) -> Iterator[dict[str, Any]]:
        while True:
            socket.settimeout(_remaining(deadline))
            data = socket.recv()
            if data == "":
                raise websocket.WebSocketConnectionClosedException()
            message = json.loads(data)
            if message.get("parent_header", {}).get("msg_id") == message_id:
                yield message

    def _wait_for_kernel(self, socket: websocket.WebSocket, deadline: float) -> None:
        request = self._message("kernel_info_request", {})
        socket.settimeout(_remaining(deadline))
        socket.send(json.dumps(request))
        for message in self._receive(socket, request["header"]["msg_id"], deadline):
            if message["channel"] == "shell" and message["header"]["msg_type"] == "kernel_info_reply":
                return

    def _execute(self, code: str, deadline: float) -> Iterator[ExecutionEvent]:
        request = self._message(
            "execute_request",
            {
                "code": code,
                "silent": False,
                "store_history": True,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
        )
        sent = idle = replied = False
        error = None
        for attempt in range(2):
            try:
                if self._socket is None:
                    self._socket = self._open_socket(deadline, reconnect=attempt > 0)
                socket = self._socket
                if not sent:
                    # A half-closed idle socket can accept a write before recv reports EOF.
                    self._wait_for_kernel(socket, deadline)
                    socket.settimeout(_remaining(deadline))
                    socket.send(json.dumps(request))
                    sent = True
                # Jupyter buffers disconnected messages for the same session. Resume reading without replaying code.
                for message in self._receive(socket, request["header"]["msg_id"], deadline):
                    channel, kind, content = message["channel"], message["header"]["msg_type"], message["content"]
                    if channel == "shell" and kind == "execute_reply":
                        replied = True
                        if content.get("status") == "error" and error is None:
                            error = content
                    elif channel == "iopub":
                        if kind == "status" and content.get("execution_state") == "idle":
                            idle = True
                        elif kind == "stream" and content["name"] in {"stdout", "stderr"}:
                            yield ExecutionEvent(content["name"], {"text": content["text"]})
                        elif kind in {"display_data", "execute_result"}:
                            yield ExecutionEvent(kind, content["data"])
                        elif kind == "error":
                            error = content
                            yield ExecutionEvent("error", content)
                    if replied and idle:
                        if error is not None:
                            raise RemoteError(error["ename"], error["evalue"], error["traceback"])
                        return
            except (
                ConnectionError,
                ssl.SSLError,
                websocket.WebSocketConnectionClosedException,
                websocket.WebSocketAddressException,
            ):
                self._disconnect()
                if attempt:
                    raise PhantomGPUError("Colab kernel websocket disconnected after reconnecting.") from None

    def run(self, code: str, *, timeout: float = 3600) -> Iterator[ExecutionEvent]:
        deadline = monotonic() + timeout
        try:
            if self._kernel_id is None:
                response = self._request("POST", "/api/kernels", deadline=deadline, json={})
                _check_response(response)
                self._kernel_id = response.json()["id"]
            yield from self._execute(code, deadline)
        except (ExecutionTimeout, websocket.WebSocketTimeoutException, TimeoutError):
            if self._kernel_id is not None:
                try:
                    response = self._request(
                        "POST", f"/api/kernels/{self._kernel_id}/interrupt", deadline=monotonic() + 5
                    )
                    _check_response(response)
                except PhantomGPUError:
                    _LOGGER.warning("Could not interrupt the Colab kernel for runtime %s.", self.name)
            raise ExecutionTimeout("Colab kernel execution exceeded its time limit.") from None
        except websocket.WebSocketException:
            self._disconnect()
            raise PhantomGPUError("Colab kernel websocket failed.") from None

    def _disconnect(self) -> None:
        socket, self._socket = self._socket, None
        if socket is not None:
            socket.shutdown()

    def close(self) -> None:
        if not self._closed:
            try:
                self._disconnect()
            finally:
                self._provider.delete_runtime(self.name)
                self._closed = True
