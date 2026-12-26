"""The web server of the dashboard: a read-only JSON API and the built web page (``dashboard/dist``).

There is no login, so it is meant for this machine only: scripts/serve_dashboard.py listens on a loopback address, and
requests for another host name are refused. Without that check any web page could read the answers through a host name that
it points at 127.0.0.1 (DNS rebinding).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.platform.dashboard.sources import MOST, Cached, Datasets, Experiments, NotFound, overview

logger = logging.getLogger(__name__)

HOSTS = ["localhost", "127.0.0.1"]
FRESH_S = 15.0
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                               "font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin",
}


def create_app(datasets: Datasets, experiments: Experiments, page: Path | None = None) -> FastAPI:
    """``page``: folder of the built web page; without it only the API answers."""
    app = FastAPI(title="APCL dashboard", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)
    summary, gates = Cached(lambda: overview(experiments), FRESH_S), Cached(experiments.gates, FRESH_S)

    @app.middleware("http")
    async def headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        for name, value in HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    @app.exception_handler(NotFound)
    async def not_found(_request: Request, error: NotFound) -> JSONResponse:
        return JSONResponse({"error": "not_found", "detail": str(error)}, 404)

    @app.exception_handler(Exception)
    async def failed(request: Request, error: Exception) -> JSONResponse:
        logger.error("%s: %s", request.url.path, error, exc_info=error)  # the reason stays in the log: it may name local paths
        return JSONResponse({"error": "unavailable"}, 503, HEADERS)  # made outside the middleware above

    @app.get("/api/overview")
    def get_overview() -> dict[str, Any]:
        return summary()

    @app.get("/api/gates")
    def get_gates() -> list[dict[str, Any]]:
        return gates()

    @app.get("/api/datasets")
    def get_datasets() -> dict[str, Any]:
        return {"datasets": datasets.splits, "sequences": datasets.sequence_list(), "model": datasets.detect is not None}

    @app.get("/api/frames/{sequence}/{index}")
    def get_frame(sequence: str, index: int, model: bool = False) -> dict[str, Any]:
        return datasets.frame(sequence, index, model)

    @app.get("/api/sequences/{sequence}")
    def get_tracks(sequence: str) -> dict[str, Any]:
        return datasets.tracks(sequence)

    @app.get("/api/queues")
    def get_queues() -> list[dict[str, Any]]:
        return experiments.queues()

    @app.get("/api/queues/{dataset}/{strategy}")
    def get_queue(dataset: str, strategy: str, start: int = 0, limit: int = MOST, timeofday: str = "", weather: str = "", has: str = "") -> dict[str, Any]:
        if start < 0 or not 1 <= limit <= MOST:
            raise NotFound(f"pictures start at 0, and one answer has 1 to {MOST}")
        return experiments.queue(f"{dataset}/{strategy}", start, limit, datasets.keyframes.get("train", {}),
                                 {"timeofday": timeofday, "weather": weather, "has": has})

    @app.get("/api/pictures/kitti_tracking/{sequence}/{index}")
    def get_tracking_picture(sequence: str, index: int) -> FileResponse:
        return FileResponse(datasets.tracking_picture(sequence, index), headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/pictures/bdd100k/{name}")
    def get_bdd100k_picture(name: str) -> FileResponse:
        return FileResponse(datasets.bdd100k_picture(name), headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/{rest:path}")
    def unknown(rest: str) -> None:
        raise NotFound(f"no address /api/{rest}")

    if page:
        app.mount("/", StaticFiles(directory=page, html=True), name="page")
    return app
