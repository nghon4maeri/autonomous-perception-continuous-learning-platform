"""What a Colab session of this project runs. scripts/colab_job.py starts it; it needs only the standard library.

Colab has no attached datasets, and its own /kaggle/input cannot be written. This program lays out the same public Kaggle
datasets in another folder, as a Kaggle notebook has them, adds pictures of ZOD from Hugging Face when the job needs them, and then runs kaggle_entry.py on it, which compares every file with its sha256, trains and writes the output.
"""

from __future__ import annotations

import gzip
import http.client
import io
import json
import os
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

BUNDLE, INPUT, OUTPUT = Path("/content/bundle.tar.gz"), Path("/content/input"), Path("/kaggle/working")
STARTED, ENDED = "started.json", "ended.json"  # written first and last, with the names of the files at that moment
ADDRESS = "https://www.kaggle.com/api/v1/datasets/download/{}"  # public datasets need no login
KITTI, BDD100K = "garymk/kitti-3d-object-detection-dataset", "marquis03/bdd100k"
KITTI_PARTS = ("training/image_2/", "training/label_2/", "training/calib/", "devkit_object/mapping/")
POINT_CLOUDS = "training/velodyne/"  # 13 GB, only for the 3D detector
# A copy of the Zenseact Open Dataset (CC BY-SA 4.0) at 1280 x 720, at a fixed version; one archive with 22 GB.
ZOD = "https://huggingface.co/datasets/8bits-ai/ZOD-Mini-2D-Road-Scenes/resolve/244c5a10859c6951830112fdb97072b83dddf92e/1280x720_images.tar.gz"
BLOCK = 32 * 2**20
PAUSE_S = 5  # before a block is asked for again, doubled each time


class RemoteFile(io.RawIOBase):
    """A file on a server, read in blocks: of an archive with 32 GB only the needed part is loaded."""

    def __init__(self, url: str) -> None:
        # The address leads to a signed one that is valid for a limited time, so every block asks for it again.
        self.url, self.position, self.start, self.block = url, 0, 0, b""
        with self._open(0, 0) as answer:
            self.size = int(answer.headers["Content-Range"].rsplit("/", 1)[1])

    def _open(self, first: int, last: int):
        answer = urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"}), timeout=120)
        if answer.status != 206:
            raise OSError(f"{self.url} does not give parts of a file (status {answer.status})")
        return answer

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def read(self, size: int = -1) -> bytes:
        end = self.size if size < 0 else min(self.position + size, self.size)
        parts = []
        while self.position < end:
            at = self.position - self.start
            if not 0 <= at < len(self.block):
                self._load()
                at = 0
            part = self.block[at : at + end - self.position]
            parts.append(part)
            self.position += len(part)
        return b"".join(parts)

    def _load(self) -> None:
        last = min(self.position + BLOCK, self.size) - 1
        for attempt in range(5):
            try:
                with self._open(self.position, last) as answer:
                    block = answer.read()
                if len(block) == last - self.position + 1:
                    self.start, self.block = self.position, block
                    return
            except (OSError, http.client.HTTPException):
                if attempt == 4:
                    raise
            time.sleep(PAUSE_S * 2**attempt)
        raise OSError(f"{self.url}: a part of the file came back too short")


def unpack(archive: zipfile.ZipFile, wanted: Callable[[str], bool], target: Path) -> int:
    """In the order of the archive, so that every block is loaded once. -> number of files"""
    entries = sorted((e for e in archive.infolist() if not e.is_dir() and wanted(e.filename)), key=lambda e: e.header_offset)
    for entry in entries:
        archive.extract(entry, target)
    return len(entries)


def unpack_some(source: io.RawIOBase, wanted: set[str], target: Path) -> int:
    """The pictures with these names from a packed tar file, which can only be read from start to end. -> number of files"""
    target.mkdir(parents=True)
    missing = set(wanted)
    with tarfile.open(fileobj=source, mode="r|gz") as archive:
        for entry in archive:
            name = Path(entry.name).name
            if name in missing and entry.isfile():
                (target / name).write_bytes(archive.extractfile(entry).read())
                missing.remove(name)
                if not missing:
                    break
    return len(wanted) - len(missing)  # kaggle_entry.py stops when one is missing


def attach(job: dict) -> None:
    parts = (*KITTI_PARTS, POINT_CLOUDS) if "velodyne" in job else KITTI_PARTS
    with zipfile.ZipFile(RemoteFile(ADDRESS.format(KITTI))) as archive:
        count = unpack(archive, lambda name: any(f"/{part}" in f"/{name}" for part in parts), INPUT / "kitti-3d")
    print(f"KITTI: {count} files", flush=True)
    (INPUT / "kitti-tracking" / "training" / "image_02").mkdir(parents=True)  # colab_job.py refuses a job that reads tracking
    if "bdd100k" in job:
        with zipfile.ZipFile(RemoteFile(ADDRESS.format(BDD100K))) as archive:
            count = unpack(archive, lambda name: name.endswith(".jpg") and "test" not in name.split("/"), INPUT / "bdd100k")
        print(f"BDD100K: {count} pictures", flush=True)
    if "zod" in job:
        wanted = json.loads(gzip.decompress((INPUT / "bundle" / "inputs" / f"{job['zod']}.bin").read_bytes()))
        print(f"ZOD: {unpack_some(RemoteFile(ZOD), set(wanted), INPUT / 'zod')} pictures", flush=True)


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mark(STARTED)
    try:
        return train()
    finally:
        mark(ENDED)


def mark(name: str) -> None:
    (OUTPUT / name).write_text(json.dumps(sorted(p.name for p in OUTPUT.iterdir())))


def train() -> int:
    bundle = INPUT / "bundle"
    bundle.mkdir(parents=True)
    with BUNDLE.open("wb") as whole:  # it came in parts, because a long upload is cut off
        for part in sorted(BUNDLE.parent.glob(f"{BUNDLE.name}.*")):
            whole.write(part.read_bytes())
    with tarfile.open(BUNDLE) as tar:
        tar.extractall(bundle, filter="data")
    attach(json.loads((bundle / "job.json").read_text()))
    os.environ["APCL_PLACE"] = "Colab session"
    sys.path.insert(0, str(bundle))
    import kaggle_entry

    kaggle_entry.INPUT = INPUT
    return kaggle_entry.main()


if __name__ == "__main__":
    if code := main():
        raise SystemExit(code)
    print("the job is finished", flush=True)
