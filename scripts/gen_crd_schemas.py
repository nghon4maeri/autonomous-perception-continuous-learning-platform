#!/usr/bin/env python
"""Generate kubeconform JSON schemas from version-pinned CRDs (task 3.8).

kubeconform has no schemas for KServe/KEDA kinds; ``scripts/validate_k8s.sh`` refuses
``-ignore-missing-schemas`` for APCL resources, so the schemas are vendored under
``configs/kubernetes/crd-schemas/<group>/<kind>_<version>.json`` (the CRDs-catalog layout) and
regenerated with this script from the pinned sources listed in ``SOURCES.yaml`` there.

Conversion follows kubeconform's ``scripts/openapi2jsonschema.py`` (v0.8.0): every object with
``properties`` gets ``additionalProperties: false`` (so ``-strict`` rejects unknown fields, the
root included) and ``format: int-or-string`` becomes ``oneOf [string, integer]``. Unlike
upstream, objects marked ``x-kubernetes-preserve-unknown-fields: true`` stay open, as the API
server treats them.

  python scripts/gen_crd_schemas.py --out configs/kubernetes/crd-schemas \\
      --kind InferenceService --kind ServingRuntime --kind ScaledObject \\
      <kserve-crd chart dir>/templates/*.yaml <keda-2.21.2.yaml>
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml


def to_strict(node: Any) -> Any:
    """Return a copy with additionalProperties=false on closed objects and int-or-string fixed."""
    if isinstance(node, list):
        return [to_strict(v) for v in node]
    if not isinstance(node, dict):
        return node
    out = {k: to_strict(v) for k, v in node.items()}
    if out.get("format") == "int-or-string":
        out.pop("format")
        out["oneOf"] = [{"type": "string"}, {"type": "integer"}]
    if (
        "properties" in out
        and "additionalProperties" not in out
        and not out.get("x-kubernetes-preserve-unknown-fields")
    ):
        out["additionalProperties"] = False
    return out


def crd_schemas(docs: list[dict], kinds: set[str], apis: set[str] | None = None) -> dict[str, dict]:
    """{"<group>/<kind lower>_<version>.json": schema} for served versions of the wanted kinds.

    ``apis`` ("<group>/<version>") keeps only those API versions; None keeps every served one.
    """
    out: dict[str, dict] = {}
    for d in docs:
        if not d or d.get("kind") != "CustomResourceDefinition":
            continue
        spec = d["spec"]
        kind = spec["names"]["kind"]
        if kind not in kinds:
            continue
        for ver in spec["versions"]:
            if not ver.get("served", False):
                continue
            if apis is not None and f"{spec['group']}/{ver['name']}" not in apis:
                continue
            schema = copy.deepcopy(ver["schema"]["openAPIV3Schema"])
            # Some CRDs (Istio) declare only spec/status at the root; every object also carries
            # these, and the root is strict (additionalProperties: false) like every other level.
            props = schema.setdefault("properties", {})
            props.setdefault("apiVersion", {"type": "string"})
            props.setdefault("kind", {"type": "string"})
            props.setdefault("metadata", {"type": "object"})
            out[f"{spec['group']}/{kind.lower()}_{ver['name']}.json"] = to_strict(schema)
    return out


def load_yaml_docs(paths: list[Path]) -> list[dict]:
    docs: list[dict] = []
    for p in paths:
        try:
            docs += [d for d in yaml.safe_load_all(p.read_text()) if d]
        except yaml.YAMLError:
            # Helm templates with {{ }} are not YAML; CRD templates in kserve-crd are plain.
            print(f"skip (not plain YAML): {p}", file=sys.stderr)
    return docs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("sources", nargs="+", type=Path, help="CRD YAML files")
    ap.add_argument("--kind", action="append", required=True, help="CRD kind to export (repeat)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--api", action="append", help="keep only <group>/<version> (repeat)")
    args = ap.parse_args(argv)
    apis = set(args.api) if args.api else None
    schemas = crd_schemas(load_yaml_docs(args.sources), set(args.kind), apis)
    missing = {
        k for k in args.kind if not any(Path(n).name.startswith(k.lower() + "_") for n in schemas)
    }
    if missing:
        print(f"error: no served CRD version found for {sorted(missing)}", file=sys.stderr)
        return 1
    for name, schema in sorted(schemas.items()):
        path = args.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(schema, sort_keys=True, separators=(",", ":")) + "\n"
        path.write_text(data)
        print(f"{hashlib.sha256(data.encode()).hexdigest()}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
