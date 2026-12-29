"""src/platform/serving/kserve.py against a small server that speaks the protocol of Triton."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from src.perception.detection.remote import build_remote_predictor
from src.platform.serving.kserve import KServeSession, ModelUnavailable
from tests.helpers import FakeOnnxSession

CAR = (320.0, 320.0, 100.0, 50.0, 0, 0.9)


class Model(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.status, self.wait, self.cut, self.asked, self.connections, self.drop = 200, 0.0, 0, [], 0, False
        self.onnx = FakeOnnxSession(lambda _i: [CAR])
        self.url = f"http://127.0.0.1:{self.server_port}/v2/models/yolo11n/infer"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.server.connections += 1

    def log_message(self, *a): ...

    def answer(self, status, body=b"", **headers):
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if self.server.drop:  # without telling the client, as a replica that is taken away
            self.close_connection = True

    def do_GET(self):
        self.answer(200 if self.path == "/v2/models/yolo11n/ready" else 404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(self.server.wait)
        if self.server.status != 200:
            return self.answer(self.server.status, b"RBAC: access denied")
        length = int(self.headers["Inference-Header-Content-Length"])
        (tensor,) = json.loads(body[:length])["inputs"]
        picture = np.frombuffer(body, "<f4", offset=length).reshape(tensor["shape"])
        self.server.asked.append(picture)
        output = np.asarray(self.server.onnx.run(None, {"images": picture})[0], dtype="<f4")
        content = output.tobytes()
        head = json.dumps({"outputs": [{"name": "output0", "datatype": "FP32", "shape": list(output.shape),
                                        "parameters": {"binary_data_size": len(content)}}]}).encode()
        self.answer(200, (head + content)[:len(head) + len(content) - self.server.cut], Inference_Header_Content_Length=str(len(head)))


@pytest.fixture
def model():
    server = Model()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_the_same_boxes_as_from_a_local_session(model):
    from pathlib import Path

    from scripts.serve_gateway import build_predictor

    picture = np.random.default_rng(0).integers(0, 255, (375, 1242, 3), dtype=np.uint8)
    local, publisher = build_predictor(Path("fake.onnx"))
    publisher._sess, publisher._input_name = FakeOnnxSession(lambda _i: [CAR]), "images"
    remote, session = build_remote_predictor(model.url)
    assert session.ready() and remote(picture) == local(picture) != []
    np.testing.assert_array_equal(model.asked[0], publisher._preprocess(picture))  # the tensor arrives as it was made


def test_connection_is_kept_and_replaced_when_the_replica_has_gone(model):
    session, tensor = KServeSession(model.url), np.zeros((1, 3, 32, 32), dtype=np.float32)
    for _ in range(3):
        session.run(None, {"images": tensor})
    assert model.connections == 1
    model.drop = True
    session.run(None, {"images": tensor})
    time.sleep(0.1)
    session.run(None, {"images": tensor})
    assert model.connections == 2 and len(model.asked) == 5


@pytest.mark.parametrize("change", [{"status": 403}, {"status": 503}, {"cut": 4}, {"wait": 0.5}])
def test_no_usable_answer_is_one_kind_of_error(model, change):
    for name, value in change.items():
        setattr(model, name, value)
    with pytest.raises(ModelUnavailable):
        KServeSession(model.url, timeout=0.2).run(None, {"images": np.zeros((1, 3, 32, 32), dtype=np.float32)})
    assert len(model.asked) <= 1  # a slow answer is not asked for again


def test_nobody_there():
    session = KServeSession("http://127.0.0.1:9/v2/models/m/infer")
    assert not session.ready()
    with pytest.raises(ModelUnavailable, match="127.0.0.1"):
        session.run(None, {"images": np.zeros((1, 3, 32, 32), dtype=np.float32)})


@pytest.mark.parametrize("url", ["https://a/v2/models/m/infer", "http:///v2/models/m/infer", "http://a/v2/models/m"])
def test_wrong_address_is_refused(url):
    with pytest.raises(ValueError, match="expected http"):
        KServeSession(url)
