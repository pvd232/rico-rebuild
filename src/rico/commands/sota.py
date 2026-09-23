"""Run the promoted SOTA rebuild declared in ``benchmarks/sota.yaml``.

The command reads the promoted benchmark ID, variant ID, upstream run
references, and source-file inventory from a manifest:

    python -m rico.commands.sota \
      --root /Users/machina/Developer/ChatGPT/mantra-rebuild \
      --device mps

Use ``--dry-run`` to print the exact pipeline arguments without starting VIPER
execution. Use ``--validate-manifest`` to verify that the manifest's
``source_inventory.files`` still matches the current static import closure
rooted at ``rico.commands.sota``.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from rico.commands.family64 import DEFAULT_RUNS as PRIOR_SOURCE_RUNS
from rico.commands.run_cluster64_hopfield import (
    RunSelection,
    execute_cluster64_pipeline,
)

DEFAULT_MANIFEST = Path("benchmarks/sota.yaml")
SOURCE_ROOT = Path("src/rico")
LOCAL_INPUT_PATHS: tuple[Path, ...] = (
    Path("evidence/priors/source_catalog.json"),
    Path("evidence/priors/uniprot_feature_sources.json"),
)


def _resolved_manifest_path(root: Path, manifest: Path) -> Path:
    """Resolve one manifest path relative to the repository root."""
    return manifest if manifest.is_absolute() else root / manifest


def load_sota_manifest(root: Path, manifest: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load the canonical promoted-SOTA manifest."""
    manifest_path = _resolved_manifest_path(root, manifest)
    loaded = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"SOTA manifest must be a mapping: {manifest_path}")
    return loaded


def _section(manifest: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Return a required mapping section from the SOTA manifest."""
    value = manifest.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"SOTA manifest section must be a mapping: {key}")
    return value


def _text(section: Mapping[str, Any], key: str) -> str:
    """Return a required string field from one manifest section."""
    value = section.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"SOTA manifest field must be a non-empty string: {key}")
    return value


def _number(section: Mapping[str, Any], key: str) -> float:
    """Return a required numeric field from one manifest section."""
    value = section.get(key)
    if not isinstance(value, int | float):
        raise ValueError(f"SOTA manifest field must be numeric: {key}")
    return float(value)


def _optional_run_reference(
    root: Path,
    section: Mapping[str, Any],
    key: str,
    override: RunSelection | None,
) -> RunSelection | None:
    """Resolve an optional repo-local or Viper cloud run reference."""
    if override is not None:
        override_text = str(override)
        return override_text if override_text.startswith("viper://") else Path(override)
    value = section.get(key)
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"SOTA run input must be a run-reference string or null: {key}"
        )
    if value.startswith("viper://"):
        return value
    selected = Path(value)
    return selected if selected.is_absolute() else root / selected


def _required_run_reference(
    root: Path,
    section: Mapping[str, Any],
    key: str,
    override: RunSelection | None,
) -> RunSelection:
    """Resolve a required repo-local or Viper cloud run reference."""
    selected = _optional_run_reference(root, section, key, override)
    if selected is None:
        raise ValueError(f"SOTA run input is required: {key}")
    return selected


def _module_path(root: Path, module_name: str) -> Path | None:
    """Map a ``rico`` module name to its source file when it exists."""
    if module_name == "rico":
        candidate = root / SOURCE_ROOT / "__init__.py"
    elif module_name.startswith("rico."):
        suffix = Path(*module_name.split(".")[1:])
        module_file = root / SOURCE_ROOT / suffix.with_suffix(".py")
        package_file = root / SOURCE_ROOT / suffix / "__init__.py"
        candidate = module_file if module_file.exists() else package_file
    else:
        return None
    return candidate if candidate.exists() else None


def _module_name_for_path(root: Path, source_path: Path) -> str:
    """Return the importable ``rico`` module name for one source file."""
    relative = source_path.relative_to(root / "src").with_suffix("")
    if relative.name == "__init__":
        relative = relative.parent
    return ".".join(relative.parts)


def _relative_import_module(current_module: str, level: int, module: str | None) -> str:
    """Resolve one relative import to an absolute module name."""
    parts = current_module.split(".")
    package_parts = parts[:-1]
    if level > len(package_parts) + 1:
        raise ValueError(f"relative import escapes package: {current_module}")
    base = package_parts[: len(package_parts) - level + 1]
    if module:
        base.extend(module.split("."))
    return ".".join(base)


def _imported_rico_modules(root: Path, source_path: Path) -> Iterable[str]:
    """Yield ``rico`` modules imported by one Python source file."""
    current_module = _module_name_for_path(root, source_path)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "rico" or alias.name.startswith("rico."):
                    yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                module_name = _relative_import_module(
                    current_module,
                    node.level,
                    node.module,
                )
            else:
                module_name = node.module or ""
            if module_name == "rico" or module_name.startswith("rico."):
                yield module_name


def collect_source_inventory(root: Path) -> list[dict[str, Any]]:
    """Return the static ``src/rico`` import closure for ``rico.commands.sota``."""
    pending = ["rico.commands.sota"]
    seen_modules: set[str] = set()
    seen_files: set[Path] = set()
    while pending:
        module_name = pending.pop()
        if module_name in seen_modules:
            continue
        seen_modules.add(module_name)
        source_path = _module_path(root, module_name)
        if source_path is None:
            continue
        seen_files.add(source_path)
        for imported in _imported_rico_modules(root, source_path):
            if imported not in seen_modules:
                pending.append(imported)

    inventory: list[dict[str, Any]] = []
    for source_path in sorted(seen_files):
        raw = source_path.read_bytes()
        inventory.append(
            {
                "path": source_path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }
        )
    return inventory


def collect_prior_source_runs() -> dict[str, str]:
    """Return the prior source runs used by the source-derived family64 rebuild."""
    return dict(sorted(PRIOR_SOURCE_RUNS.items()))


def collect_local_input_inventory(root: Path) -> list[dict[str, Any]]:
    """Return local evidence files read by the source-derived prior rebuild."""
    inventory: list[dict[str, Any]] = []
    for relative_path in LOCAL_INPUT_PATHS:
        path = root / relative_path
        raw = path.read_bytes()
        inventory.append(
            {
                "path": relative_path.as_posix(),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }
        )
    return inventory


def validate_source_inventory(root: Path, manifest: Mapping[str, Any]) -> None:
    """Require the manifest source inventory to match the current import closure."""
    inventory = _section(manifest, "source_inventory")
    files = inventory.get("files")
    if not isinstance(files, list):
        raise ValueError("SOTA manifest source_inventory.files must be a list")
    expected = collect_source_inventory(root)
    if files != expected:
        raise ValueError("SOTA manifest source inventory is out of sync")
    prior_source_runs = manifest.get("prior_source_runs")
    if prior_source_runs != collect_prior_source_runs():
        raise ValueError("SOTA manifest prior_source_runs is out of sync")
    local_input_inventory = manifest.get("local_input_inventory")
    if local_input_inventory != collect_local_input_inventory(root):
        raise ValueError("SOTA manifest local_input_inventory is out of sync")


def _source_prior_intermediate_run(
    root: Path,
    manifest: Mapping[str, Any],
    key: str,
) -> RunSelection | None:
    """Resolve one reusable source-derived prior intermediate run."""
    section = manifest.get("source_prior_intermediate_runs")
    if section is None:
        return None
    if not isinstance(section, Mapping):
        raise ValueError("source_prior_intermediate_runs must be a mapping")
    return _optional_run_reference(root, section, key, None)


def planned_sota_arguments(
    root: Path,
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    device: str | None = None,
    coefficient_run: RunSelection | None = None,
    response_base_run: RunSelection | None = None,
    multiplex_run: RunSelection | None = None,
    ctrl19_run: RunSelection | None = None,
    response_bundle_run: RunSelection | None = None,
    benchmark_spec: Path | None = None,
    reuse_promoted_multiplex: bool = False,
    reuse_promoted_intermediates: bool = False,
    reuse_source_prior_intermediates: bool = False,
) -> dict[str, Any]:
    """Return the exact ``execute_cluster64_pipeline`` arguments for SOTA."""
    manifest = load_sota_manifest(root, manifest_path)
    promoted = _section(manifest, "promoted_sota")
    run_inputs = _section(manifest, "run_inputs")
    command_defaults = _section(manifest, "command_defaults")
    selected_device = device or _text(command_defaults, "device")

    selected_multiplex_run = multiplex_run
    rebuild_multiplex_from_source_priors = True
    if reuse_promoted_multiplex or reuse_promoted_intermediates:
        selected_multiplex_run = _required_run_reference(
            root,
            run_inputs,
            "promoted_multiplex_run",
            None,
        )
        rebuild_multiplex_from_source_priors = False
    if multiplex_run is not None:
        selected_multiplex_run = _required_run_reference(
            root,
            run_inputs,
            "promoted_multiplex_run",
            multiplex_run,
        )
        rebuild_multiplex_from_source_priors = False

    selected_ctrl19_run = ctrl19_run
    selected_response_bundle_run = response_bundle_run
    selected_gene_catalog_run = None
    selected_protein_domains_run = None
    selected_interaction_family_run = None
    if reuse_promoted_intermediates:
        selected_ctrl19_run = _optional_run_reference(
            root, run_inputs, "ctrl19_run", None
        )
        selected_response_bundle_run = _optional_run_reference(
            root,
            run_inputs,
            "response_bundle_run",
            None,
        )
    if reuse_source_prior_intermediates:
        selected_gene_catalog_run = _source_prior_intermediate_run(
            root, manifest, "gene_catalog_run"
        )
        selected_protein_domains_run = _source_prior_intermediate_run(
            root, manifest, "protein_domains_run"
        )
        selected_interaction_family_run = _source_prior_intermediate_run(
            root, manifest, "interaction_family_run"
        )

    return {
        "root": root,
        "device_type": selected_device,
        "variant_keys": (_text(promoted, "variant_id"),),
        "experiment_id": _text(promoted, "experiment_id"),
        "coefficient_run": coefficient_run,
        "response_base_run": response_base_run,
        "multiplex_run": selected_multiplex_run,
        "ctrl19_run": selected_ctrl19_run,
        "response_bundle_run": selected_response_bundle_run,
        "rebuild_multiplex_from_source_priors": rebuild_multiplex_from_source_priors,
        "gene_catalog_run": selected_gene_catalog_run,
        "protein_domains_run": selected_protein_domains_run,
        "interaction_family_run": selected_interaction_family_run,
        "benchmark_id": _text(promoted, "benchmark_id"),
        "benchmark_spec": (
            benchmark_spec
            if benchmark_spec is not None
            else root / _text(promoted, "benchmark_spec")
        ),
        "threshold": _number(command_defaults, "reported_threshold"),
    }


def execute_sota(
    root: Path,
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    device: str | None = None,
    coefficient_run: RunSelection | None = None,
    response_base_run: RunSelection | None = None,
    multiplex_run: RunSelection | None = None,
    ctrl19_run: RunSelection | None = None,
    response_bundle_run: RunSelection | None = None,
    benchmark_spec: Path | None = None,
    reuse_promoted_multiplex: bool = False,
    reuse_promoted_intermediates: bool = False,
    reuse_source_prior_intermediates: bool = False,
) -> dict[str, Any]:
    """Run the manifest-selected promoted SOTA pipeline."""
    arguments = planned_sota_arguments(
        root,
        manifest_path=manifest_path,
        device=device,
        coefficient_run=coefficient_run,
        response_base_run=response_base_run,
        multiplex_run=multiplex_run,
        ctrl19_run=ctrl19_run,
        response_bundle_run=response_bundle_run,
        benchmark_spec=benchmark_spec,
        reuse_promoted_multiplex=reuse_promoted_multiplex,
        reuse_promoted_intermediates=reuse_promoted_intermediates,
        reuse_source_prior_intermediates=reuse_source_prior_intermediates,
    )
    return execute_cluster64_pipeline(**arguments)


def _jsonable_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Convert planned pipeline arguments to JSON-safe values."""
    return {
        key: (
            value
            if isinstance(value, str)
            else str(value)
            if isinstance(value, Path)
            else list(value)
            if isinstance(value, tuple)
            else value
        )
        for key, value in arguments.items()
    }


def _parser() -> argparse.ArgumentParser:
    """Build the canonical promoted-SOTA command-line interface."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--coefficient-run")
    parser.add_argument("--response-base-run")
    parser.add_argument("--multiplex-run")
    parser.add_argument("--ctrl19-run")
    parser.add_argument("--response-bundle-run")
    parser.add_argument("--benchmark-spec", type=Path)
    parser.add_argument("--reuse-promoted-multiplex", action="store_true")
    parser.add_argument("--reuse-promoted-intermediates", action="store_true")
    parser.add_argument("--reuse-source-prior-intermediates", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-source-inventory", action="store_true")
    parser.add_argument("--validate-manifest", action="store_true")
    return parser


def main() -> None:
    """Execute or inspect the manifest-selected promoted SOTA pipeline."""
    arguments = _parser().parse_args()
    root = arguments.root.resolve()
    if arguments.print_source_inventory:
        print(json.dumps(collect_source_inventory(root), indent=2, sort_keys=True))
        return
    manifest = load_sota_manifest(root, arguments.manifest)
    if arguments.validate_manifest:
        validate_source_inventory(root, manifest)
        print("SOTA manifest source inventory matches src/rico import closure.")
        return
    planned = planned_sota_arguments(
        root,
        manifest_path=arguments.manifest,
        device=arguments.device,
        coefficient_run=arguments.coefficient_run,
        response_base_run=arguments.response_base_run,
        multiplex_run=arguments.multiplex_run,
        ctrl19_run=arguments.ctrl19_run,
        response_bundle_run=arguments.response_bundle_run,
        benchmark_spec=arguments.benchmark_spec,
        reuse_promoted_multiplex=arguments.reuse_promoted_multiplex,
        reuse_promoted_intermediates=arguments.reuse_promoted_intermediates,
        reuse_source_prior_intermediates=(arguments.reuse_source_prior_intermediates),
    )
    if arguments.dry_run:
        print(json.dumps(_jsonable_arguments(planned), indent=2, sort_keys=True))
        return
    print(json.dumps(execute_cluster64_pipeline(**planned), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
