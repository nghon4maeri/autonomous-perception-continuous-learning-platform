# APCL MLflow Tracking Rules

Every model training run, evaluation, and model promotion must be logged to MLflow. These rules ensure reproducibility.

## Experiment Naming

- All experiments use the prefix `apcl/` — e.g., `apcl/track-a/kitti-detection`
- Never use bare experiment names without the `apcl/` prefix
- Format: `apcl/{track}/{dataset}-{task}` — e.g., `apcl/track-b/nuscenes-tracking`

## Required Parameters (every training run)

Log these BEFORE training starts:

| Parameter | Value | Example |
|---|---|---|
| `split_hash` | `adapter.compute_split_hash()` | `"a3f2b1c..."` |
| `seed` | integer | `42` |
| `hardware` | system string | `"RTX 4060 8GB VRAM, 16GB RAM, Ubuntu 24.04 WSL2"` |
| `dataset_id` | from `adapter.dataset_id` | `"kitti"` |
| `profile` | adapter profile | `"local-dev"` |
| `model_config_hash` | hash of config file | sha256 of config |

## Required Tags

| Tag | Value |
|---|---|
| `track` | `"A"`, `"B"`, or `"C"` |
| `dataset` | dataset ID |
| `split` | `"train"` / `"val"` / `"test"` |
| `source` | `"real"` or `"carla"` for synthetic data |

## Required Artifacts (per run)

- Model weights or ONNX file
- Evaluation results JSON (metrics per class)
- Config file used for the run

## Model Promotion Rules

- Promotion requires a **separate MLflow run** tagged `promotion: true`
- Promotion gate: val mAP improvement + latency within budget + CARLA test pass
- Previous model version must remain accessible in `apcl-models` bucket (rollback)
- Log rollback plan artifact before promoting

## Prohibitions

- Never claim improvement without a valid MLflow experiment ID
- Never report mAP without specifying which split and evaluation protocol
- Never delete a run — archive it with tag `archived: true` instead
