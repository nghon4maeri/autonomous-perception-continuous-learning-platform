# APCL Dataset Catalogue

This directory contains the full dataset strategy for the Autonomous Perception &
Continuous Learning Platform: manifests, canonical Python schemas, dataset adapters,
validation utilities, and test infrastructure.

---

## Directory Layout

```
datasets/
├── manifests/          # One YAML file per dataset — machine-readable metadata
│   ├── kitti.yaml
│   ├── nuscenes.yaml
│   ├── bdd100k.yaml
│   ├── carla.yaml
│   ├── waymo.yaml
│   ├── argoverse2.yaml
│   ├── tartanair.yaml
│   └── oxford_robotcar.yaml   # WITHDRAWN 2026-10-22 — do not use
├── schemas/            # JSON Schema (Draft-07) for manifests and sensor frames
│   ├── dataset.schema.yaml
│   └── sensor.schema.yaml
├── adapters/           # Python adapter interface and per-dataset implementations
│   ├── schema.py       # Canonical dataclasses: SensorFrame, Annotation, …
│   ├── base.py         # Abstract DatasetAdapter base class
│   ├── validation.py   # validate_sensor_frame / validate_manifest_yaml
│   ├── kitti/
│   ├── nuscenes/
│   ├── bdd100k/
│   ├── carla/
│   ├── waymo/
│   ├── argoverse2/
│   └── tartanair/
├── splits/             # Split definition YAML files (generated, gitignored)
├── processed/          # Silver-tier intermediate files (gitignored)
├── metadata/           # Cached dataset statistics (gitignored)
└── registry.yaml       # Master list of all registered datasets
```

---

## Dataset Summary

| ID | Name | Tier | Status | Sensors | Tasks |
|---|---|---|---|---|---|
| `kitti` | KITTI | primary | available | camera, lidar, gps_imu | detection, tracking |
| `nuscenes` | nuScenes | primary | registration_required | camera, lidar, radar, gps_imu | detection, tracking, prediction |
| `bdd100k` | BDD100K | primary | registration_required | camera | detection, tracking, segmentation |
| `carla` | CARLA Sim | synthetic | available | camera, lidar, radar, imu, gnss | detection, tracking, segmentation |
| `waymo` | Waymo Open Dataset | primary | approval_required | camera, lidar | detection, segmentation |
| `argoverse2` | Argoverse 2 | primary | registration_required | camera, lidar | detection, motion_forecasting |
| `tartanair` | TartanAir / TartanGround | synthetic | available | camera, imu, depth | odometry, slam |
| `oxford_robotcar` | Oxford RobotCar | deprecated | **unavailable** | — | — |

Oxford RobotCar was withdrawn on 2026-10-22. No code should depend on it.

---

## Adapter Interface

All adapters implement `DatasetAdapter` from `datasets.adapters.base`:

```python
from pathlib import Path
from datasets.adapters.kitti.adapter import KITTIDetectionAdapter

adapter = KITTIDetectionAdapter(root=Path("/data/kitti"), split="val", profile="local-dev")

for seq_id in adapter.list_sequences():
    for frame in adapter.iter_frames(seq_id):
        # frame is a SensorFrame dataclass
        print(frame.frame_id, len(frame.annotations))

split_hash = adapter.compute_split_hash()  # log to MLflow
```

### Compute Profiles

| Profile | Sequence cap | Intended use |
|---|---|---|
| `local-dev` | 5 | Day-to-day development on RTX 4060 |
| `local-gpu` | unlimited | Full local run with GPU active |
| `cloud-scale` | unlimited | CI / Kubernetes training jobs |

---

## Validation

```python
from datasets.adapters.validation import validate_sensor_frame, validate_manifest_yaml

issues = validate_sensor_frame(frame)          # returns List[str]
issues = validate_sensor_frame(frame, strict=True)  # raises ValidationError

with open("datasets/manifests/kitti.yaml") as f:
    manifest = yaml.safe_load(f)
issues = validate_manifest_yaml(manifest)
```

---

## Tests

```bash
# Schema and validation unit tests (no dataset download required)
pytest tests/datasets/test_schema.py -v

# Adapter contract tests (uses synthetic minimal data)
pytest tests/datasets/test_adapters.py -v

# Manifest YAML validation (parametrized over all manifests/)
pytest tests/datasets/test_manifests.py -v
```

---

## Documentation

| Document | Content |
|---|---|
| `docs/data/DATASET_STRATEGY.md` | Tier classification, download sequencing, compute profiles |
| `docs/data/DATASET_COMPARISON.md` | 16-column comparison table across all 8 datasets |
| `docs/data/DATASET_LICENSES.md` | License details, BibTeX citations, compliance checklist |
| `docs/data/DATASET_DOWNLOAD_PLAN.md` | Five-phase download plan with MinIO bucket layout |
| `docs/data/DATASET_SPLIT_POLICY.md` | Sequence-level split policy, leakage prevention rules |
| `docs/data/DATA_PIPELINE.md` | End-to-end pipeline: Raw → Bronze → Silver → Gold |
