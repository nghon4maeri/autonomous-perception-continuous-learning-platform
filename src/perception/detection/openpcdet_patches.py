"""The changes that make PointPillar of OpenPCDet run on Python 3.12, torch 2.5 and numpy 1.26, with two CUDA ops.

OpenPCDet (Apache-2.0, https://github.com/open-mmlab/OpenPCDet) is cloned at COMMIT and patched in place:

* its packages import every model and dataset, and through them six more CUDA extensions, av2 and kornia. The package
  files are cut down to what PointPillar on KITTI uses, so only ``iou3d_nms`` and ``roiaware_pool3d`` are compiled;
* ``np.int``, ``np.float`` and ``np.bool`` no longer exist. They were aliases of the builtins, which replace them;
* ``SharedArray`` is imported for an option that is off, and has no wheel;
* the data preparation also wants the test split, which this training never reads.

Every change names the upstream text it expects. Anything else stops before a single file is written.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPOSITORY = "https://github.com/open-mmlab/OpenPCDet.git"
COMMIT = "233f849829b6ac19afb8af8837a0246890908755"

# file -> (sha256 of the upstream file, the whole new content)
REPLACED = {
    "pcdet/models/detectors/__init__.py": ("e1e8fe12332fa4b39671983fbadbebec887dbe753792845960f3e7536a3e1216", """\
from .detector3d_template import Detector3DTemplate
from .pointpillar import PointPillar

__all__ = {'Detector3DTemplate': Detector3DTemplate, 'PointPillar': PointPillar}


def build_detector(model_cfg, num_class, dataset):
    return __all__[model_cfg.NAME](model_cfg=model_cfg, num_class=num_class, dataset=dataset)
"""),
    "pcdet/models/backbones_3d/__init__.py": (
        "8ce9db659f47883540f597bf8f15328fef95d0d6d483c3ada48c152ad2bf8410", "__all__ = {}\n"),
    "pcdet/models/backbones_3d/pfe/__init__.py": (
        "5d577343fdce411d62a02abf009abdc83e93e76241760e03bb1951afbaf4f77d", "__all__ = {}\n"),
    "pcdet/models/backbones_3d/vfe/__init__.py": ("74a01f7db2730969059d31451e46119e064e98af415a1d427acf59f7c40f9292", """\
from .pillar_vfe import PillarVFE
from .vfe_template import VFETemplate

__all__ = {'VFETemplate': VFETemplate, 'PillarVFE': PillarVFE}
"""),
    "pcdet/models/roi_heads/__init__.py": (
        "2a6e4a051962d3e2ac2d7391c102d9f4c40bb483e3ad518fe08cc3cf8a1321ef", "__all__ = {}\n"),
    "pcdet/models/dense_heads/__init__.py": ("6564eedbf08a7a8fa12d72bba6438b074eb9e4201a57a8c308a4f52099a7aec2", """\
from .anchor_head_single import AnchorHeadSingle
from .anchor_head_template import AnchorHeadTemplate

__all__ = {'AnchorHeadTemplate': AnchorHeadTemplate, 'AnchorHeadSingle': AnchorHeadSingle}
"""),
}

_OTHER_DATASETS = ("nuscenes.nuscenes_dataset import NuScenesDataset", "waymo.waymo_dataset import WaymoDataset",
                   "pandaset.pandaset_dataset import PandasetDataset", "lyft.lyft_dataset import LyftDataset",
                   "once.once_dataset import ONCEDataset", "argo2.argo2_dataset import Argo2Dataset",
                   "custom.custom_dataset import CustomDataset")
_TEST_INFOS = """\
    dataset.set_split('test')
    kitti_infos_test = dataset.get_infos(num_workers=workers, has_label=False, count_inside_pts=False)
    with open(test_filename, 'wb') as f:
        pickle.dump(kitti_infos_test, f)
    print('Kitti info test file is saved to %s' % test_filename)
"""

# file -> [(upstream text, new text, how often it occurs)]
EDITS = {
    "pcdet/datasets/__init__.py": [(f"from .{line}\n", "", 1) for line in _OTHER_DATASETS] + [(
        "".join(f"    '{n}': {n},\n" for n in ("NuScenesDataset", "WaymoDataset", "PandasetDataset", "LyftDataset",
                                              "ONCEDataset", "CustomDataset"))
        + "    'Argo2Dataset': Argo2Dataset\n", "", 1)],
    "pcdet/datasets/kitti/kitti_dataset.py": [(_TEST_INFOS, "", 1)],
    "pcdet/utils/common_utils.py": [("import SharedArray\n", "", 1)],
    "pcdet/datasets/augmentor/database_sampler.py": [("import SharedArray\n", "", 1)],
}
# file -> how many removed numpy aliases it has
NUMPY_ALIASES = {
    "pcdet/utils/box_utils.py": 1,
    "pcdet/datasets/kitti/kitti_object_eval_python/kitti_common.py": 3,
    "pcdet/datasets/augmentor/database_sampler.py": 14,
    "pcdet/models/backbones_2d/base_bev_backbone.py": 3,
}
_ALIAS = re.compile(r"\bnp\.(int|float|bool)\b")

SEED = 666  # what train.py --fix_random_seed uses, once for the network and once for the data loader

# Written into the clone instead of its setup.py, which builds eight extensions.
BUILD_OPS = """\
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

OPS = {
    'iou3d_nms': ['iou3d_cpu.cpp', 'iou3d_nms_api.cpp', 'iou3d_nms.cpp', 'iou3d_nms_kernel.cu'],
    'roiaware_pool3d': ['roiaware_pool3d.cpp', 'roiaware_pool3d_kernel.cu'],
}
setup(name='pcdet-ops', cmdclass={'build_ext': BuildExtension}, ext_modules=[
    CUDAExtension(f'pcdet.ops.{op}.{op}_cuda', [f'pcdet/ops/{op}/src/{s}' for s in sources]) for op, sources in OPS.items()
])
"""


class PatchError(RuntimeError):
    pass


def patched(root: Path) -> dict[str, str]:
    """File below ``root`` -> its new content. Reads only; lists every mismatch at once."""
    result, wrong = {}, []
    for name, (sha256, content) in REPLACED.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha256:
            wrong.append(f"{name}: not the expected file")
        result[name] = content
    for name in sorted({*EDITS, *NUMPY_ALIASES}):
        text = (root / name).read_text()
        for old, new, count in EDITS.get(name, []):
            if (found := text.count(old)) != count:
                wrong.append(f"{name}: {old.strip().splitlines()[0]!r} occurs {found} times, not {count}")
            text = text.replace(old, new)
        if name in NUMPY_ALIASES:
            text, found = _ALIAS.subn(r"\1", text)
            if found != NUMPY_ALIASES[name]:
                wrong.append(f"{name}: {found} numpy aliases, not {NUMPY_ALIASES[name]}")
        result[name] = text
    if wrong:
        raise PatchError("OpenPCDet is not the expected version:\n" + "\n".join(wrong))
    return result


def apply(root: Path) -> None:
    """Patch a clean clone of COMMIT and write what else it needs to be used without being installed."""
    for name, content in patched(root).items():
        (root / name).write_text(content)
    (root / "pcdet" / "version.py").write_text('__version__ = "0.6.0"\n')
    (root / "build_ops.py").write_text(BUILD_OPS)


def set_seed(root: Path, seed: int) -> None:
    """The seed of train.py --fix_random_seed, which has no option for it."""
    train = root / "tools" / "train.py"
    text, found = re.subn(rf"\b{SEED}\b", str(seed), train.read_text())
    if found != 2:
        raise PatchError(f"tools/train.py: the seed {SEED} occurs {found} times, not 2")
    train.write_text(text)
