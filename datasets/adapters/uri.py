"""URI helpers for the APCL URI policy.

Scope rule:
- SensorFrame ``image_uri`` / ``point_cloud_uri`` / ``radar_uri`` /
  ``segmentation_mask_uri`` are LOCAL ``file://`` URIs (absolute, percent-encoded).
  Container formats may add a ``#fragment`` (e.g. Waymo ``#frame=3&sensor=front``).
- Kafka messages and Bronze/Silver object metadata carry the MinIO location in a
  separate ``object_uri`` field with an ``s3://`` URI.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote, urlparse

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def to_file_uri(path_or_uri: str | Path) -> str:
    """Return an absolute ``file://`` URI. Idempotent for ``file://`` strings.

    Raises ValueError for any other URI scheme (``s3://``, ``http://``…): those are not local
    files and must never be disguised as one (an ``s3://`` location belongs in ``object_uri``).
    """
    if isinstance(path_or_uri, str):
        if path_or_uri.startswith("file://"):
            return path_or_uri
        if _SCHEME_RE.match(path_or_uri):
            raise ValueError(f"Not a local path: {path_or_uri!r} (only file:// or plain paths)")
    return Path(path_or_uri).expanduser().resolve().as_uri()


def uri_to_local_path(uri: str) -> Path:
    """Convert a ``file://`` URI to a local Path (query/fragment dropped).

    Raises ValueError for bare paths or any non-file scheme.
    """
    if not isinstance(uri, str) or not uri.startswith("file://"):
        raise ValueError(f"Only file:// URIs are accepted, got {uri!r}")
    parsed = urlparse(uri)
    if parsed.netloc not in ("", "localhost"):
        raise ValueError(f"file:// URI must be local, got host {parsed.netloc!r}")
    return Path(unquote(parsed.path))


def is_s3_uri(uri: str) -> bool:
    return isinstance(uri, str) and uri.startswith("s3://")
