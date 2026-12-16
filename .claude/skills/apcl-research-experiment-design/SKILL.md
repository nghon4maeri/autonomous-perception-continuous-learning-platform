# APCL Research Experiment Design Skill

## When to Use

Activate before starting any new research task or experiment:
- Formulating a research question for a new perception approach
- Designing an ablation study
- Writing an experiment specification YAML before coding
- Reviewing experiment results for reproducibility
- Writing the research limitations section
- Planning a literature review for a new technique

## How It Works

**Research workflow (required order):**
1. **Formulate hypothesis** — write it down before any code
2. **Literature review** — use `/deep-research` skill or `ecc/skills/deep-research/`
3. **Write experiment spec** — fill in the YAML template below; get peer review
4. **Dataset validation** — verify split integrity, log split_hash
5. **Baseline first** — implement and evaluate the baseline BEFORE the proposed method
6. **Implement proposed method** — TDD: write test expectations first
7. **Evaluate** — on val set ONLY; log everything to MLflow
8. **Ablation** — one variable at a time; log each ablation as a separate MLflow run
9. **Reproducibility check** — re-run on fresh environment; compare split_hash and metrics
10. **Write report** — include limitations, negative results, and reproducibility notes

**Experiment specification template (required before coding):**
```yaml
# Save to: experiments/{name}/spec.yaml
experiment:
  name: "<short-name>"
  hypothesis: "<what you expect to find, and why>"
  dataset: "<id from datasets/registry.yaml>"
  split: "<train/val/test>"
  split_hash: "<filled after adapter.compute_split_hash()>"
  baseline: "<existing method + published result + paper reference>"
  metrics:
    - name: mAP_50
      definition: "mean Average Precision at IoU=0.5"
    - name: latency_ms
      definition: "median inference time batch=1 fp16 on RTX 4060"
  seed: 42
  hardware: "RTX 4060 8GB VRAM, 16GB RAM, Ubuntu 24.04 WSL2"
  config_path: "configs/<experiment>.yaml"
  mlflow_experiment: "apcl/<track>/<name>"
  expected_outputs:
    - "<prediction 1>"
  limitations:
    - "<known constraint or scope limitation>"
  status: draft  # draft | running | complete | negative
```

## Domain Knowledge

**Dataset selection guide:**
- KITTI: detection baselines (official split, well-studied)
- nuScenes: multi-modal experiments, tracking, prediction
- BDD100K: domain diversity, adverse weather, large scale
- CARLA: controlled ablations, rare scenarios, synthetic data
- Waymo/AV2: scale benchmarking — requires registration/approval; do NOT auto-download
- Oxford RobotCar: **WITHDRAWN 2026-10-22** — do not use; use CARLA for synthetic substitute

**Reproducibility requirements (all must be in MLflow run):**
- `split_hash` from `adapter.compute_split_hash()`
- `seed` (integer)
- `git_commit`: current HEAD hash
- `hardware` string
- `config_path` or config artifact
- `mlflow_run_id`

**Benchmark targets (RTX 4060):**
- 3D detection: mAP within ±2% of published baseline on nuScenes val
- 2D detection: mAP@0.5 within ±2% on KITTI val (official eval)
- Tracking: AMOTA within ±1% on nuScenes val

## Engineering Standards

- NEVER start coding before writing experiment spec YAML
- NEVER evaluate on test split during development — use val only
- NEVER compare against different hardware without noting it in results
- NEVER claim improvement without ablation study
- Random seed must be in EVERY experiment log
- Negative results are valid research — document and log them
- Limitations section is MANDATORY in every report
- Never fabricate numbers or claim SOTA without side-by-side comparison

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| Unrealistically high val mAP | Test set contamination | Audit split — check no test sequences in training data |
| Variance >5% across seed re-runs | Seed not fully fixed | Fix `torch.manual_seed`, `np.random.seed`, `random.seed`, `torch.backends.cudnn.deterministic=True` |
| Baseline reimplemented incorrectly | Custom reimplementation vs. official code | Compare against official code on 10-sample subset |
| Ablation confounded | Multiple variables changed simultaneously | Change ONE variable per ablation run |
| MLflow run not reproducible | Config file changed without logging | Log config as artifact: `mlflow.log_artifact("config.yaml")` |

## Testing Requirements

- Experiment spec YAML has all required fields (validate with `yamllint`)
- `split_hash` is logged to MLflow before training begins
- Baseline result matches published paper within acceptable margin (±2%)
- Each ablation is a separate MLflow run with single-variable change noted

## Acceptance Criteria

- Experiment spec YAML is complete and peer-reviewed before coding starts
- Baseline evaluated and matches published result (within ±2%)
- Proposed method evaluated on val set with all required MLflow params logged
- Ablation study covers key design decisions (one ablation per variable)
- Reproducibility verified: re-run on fresh environment gives same metrics (within seed noise)
- Report includes honest limitations section
