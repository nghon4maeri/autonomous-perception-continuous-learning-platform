"""The detector on KServe (open inference protocol v2 with Triton's binary tensors) in the place of a local ONNX session.

``KServeSession`` has the part of ``onnxruntime.InferenceSession`` that ``InferencePublisher`` uses, so the picture is prepared and
the boxes are read by the same code, wherever the model runs. Who may call the service is decided by Istio, by the identity of
the pod: there is no password here.
"""

from __future__ import annotations

import http.client
import json
import math
import threading
import urllib.parse
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np

INPUT, OUTPUT = "images", "output0"  # of the YOLO exports
MAX_ANSWER_BYTES = 64 * 2**20
_LENGTH = "Inference-Header-Content-Length"


class ModelUnavailable(RuntimeError):
    """The service gave no usable answer. The picture is not to blame: a later one may work."""


class KServeSession:
    """``url``: http://<service>/v2/models/<name>/infer. May be used by several threads; each has its own connection."""

    def __init__(self, url: str, timeout: float = 2.0) -> None:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http" or not parts.hostname or not parts.path.endswith("/infer"):
            raise ValueError(f"expected http://<service>/v2/models/<name>/infer, got {url!r}")
        self.host, self.port, self.path, self.timeout = parts.hostname, parts.port or 80, parts.path, timeout
        self._local = threading.local()

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=INPUT)]

    def get_providers(self) -> list[str]:
        return [f"KServe at {self.host}"]

    def ready(self) -> bool:
        """Whether the model is loaded and may be called from here."""
        try:
            status, _, _ = self._ask("GET", self.path.removesuffix("/infer") + "/ready", b"", {})
        except ModelUnavailable:
            return False
        return status == 200

    def run(self, _outputs: object, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        (name, tensor), = feeds.items()
        content = np.ascontiguousarray(tensor, dtype="<f4").tobytes()
        head = json.dumps({
            "inputs": [{"name": name, "shape": list(tensor.shape), "datatype": "FP32", "parameters": {"binary_data_size": len(content)}}],
            "outputs": [{"name": OUTPUT, "parameters": {"binary_data": True}}],
        }).encode()
        status, headers, body = self._ask(
            "POST", self.path, head + content, {"Content-Type": "application/octet-stream", _LENGTH: str(len(head))})
        if status != 200:
            raise ModelUnavailable(f"{self.host} answered {status}: {body[:200].decode(errors='replace')}")
        return [_tensor(headers, body)]

    def _ask(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> tuple[int, Mapping[str, str], bytes]:
        for left in (1, 0):
            kept = getattr(self._local, "connection", None)
            connection = kept or http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            self._local.connection = connection
            try:
                connection.request(method, path, body=body, headers=headers)
                answer = connection.getresponse()
                content = answer.read(MAX_ANSWER_BYTES + 1)
                if len(content) > MAX_ANSWER_BYTES:
                    raise http.client.HTTPException("the answer is too large")
                return answer.status, answer.headers, content
            except (OSError, http.client.HTTPException) as e:
                connection.close()
                self._local.connection = None
                # A kept connection may have been closed meanwhile, e.g. because its replica is gone. A slow answer is not asked for again.
                if not (left and kept and isinstance(e, ConnectionError | http.client.RemoteDisconnected)):
                    raise ModelUnavailable(f"no answer from {self.host}: {e!r}") from e
        raise AssertionError("unreachable")


def _tensor(headers: Mapping[str, str], body: bytes) -> np.ndarray:
    try:
        length = int(headers[_LENGTH])
        (output,) = [o for o in json.loads(body[:length])["outputs"] if o["name"] == OUTPUT]
        shape: Sequence[int] = output["shape"]
        if output["datatype"] != "FP32" or len(body) - length != 4 * math.prod(shape):
            raise ValueError(f"{output['datatype']} {shape} with {len(body) - length} bytes")
        return np.frombuffer(body, dtype="<f4", offset=length).reshape(shape)
    except (KeyError, TypeError, ValueError) as e:
        raise ModelUnavailable(f"not the answer of a YOLO detector: {e!r}") from e
