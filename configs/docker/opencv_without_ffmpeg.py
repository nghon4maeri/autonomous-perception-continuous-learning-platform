"""Build step of gateway.Dockerfile: replace the FFmpeg libraries inside the OpenCV package by empty ones.

OpenCV brings an old FFmpeg with many known vulnerabilities, for reading videos. The gateway only decodes single PNG and
JPEG pictures, which does not use FFmpeg, but OpenCV cannot be loaded without these files. The empty libraries have the
same names and functions; a call of one of them ends the process. Needs gcc and nm.
"""

import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

site = Path(sys.argv[1])
libs = site / "opencv_python_headless.libs"
symbols = subprocess.run(
    ["nm", "-D", "--undefined-only", str(site / "cv2" / "cv2.abi3.so")], check=True, capture_output=True, text=True
).stdout
wanted: dict[tuple[str, str], list[str]] = defaultdict(list)
for function, version, name in re.findall(r" U (\w+)@((?:LIB)(AV\w+|SW\w+)_\d+)$", symbols, re.M):
    wanted[name.lower(), version].append(function)
assert {name for name, _ in wanted} == {"avcodec", "avformat", "avutil", "swscale"}, sorted(wanted)

for (name, version), functions in wanted.items():
    (target,) = libs.glob(f"lib{name}-*.so.*")
    with tempfile.TemporaryDirectory() as tmp:
        code, exports = Path(tmp, "empty.c"), Path(tmp, "exports.map")
        code.write_text("#include <stdlib.h>\n" + "".join(f"void {f}(void) {{ abort(); }}\n" for f in functions))
        exports.write_text(f"{version} {{ global: {'; '.join(functions)}; local: *; }};\n")
        target.unlink()
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-s", "-w", "-fno-builtin", f"-Wl,-soname,{target.name}",
             f"-Wl,--version-script={exports}", "-o", str(target), str(code)], check=True,
        )
# Only FFmpeg used these, among them an OpenSSL without support.
for name in ("vpx", "crypto", "ssl", "swresample"):
    (unused,) = libs.glob(f"lib{name}-*.so.*")
    unused.unlink()
