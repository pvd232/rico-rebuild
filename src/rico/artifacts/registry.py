"""Find and materialize canonical RICO input artifacts by semantic name."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class CanonicalArtifact:
    """One named input file required by a canonical RICO workflow."""

    name: str
    path: Path
    sha256: str
    bytes: int
    data_role: str
    producer_experiment: str
    producer_variant: str
    producer_run_id: str
    producer_stage: str
    producer_artifact: str
    provenance_source: Path
    remote_uri: str


@dataclass(frozen=True)
class ArtifactLocation:
    """One verified or rejected on-disk location for a canonical artifact."""

    path: Path
    source: str
    sha256: str
    bytes: int
    verified: bool


CONTROL_STATE_SOURCE = Path("inputs/regenerated/response_target_bundle.json")
RESPONSE_COORDINATE_INPUT_SOURCE = CONTROL_STATE_SOURCE

_CANONICAL_ARTIFACTS: tuple[CanonicalArtifact, ...] = (
    CanonicalArtifact(
        name="slim_atlas",
        path=Path("inputs/response_target_dependencies/K562_essential_slim_log1p.h5ad"),
        sha256="9438ee7004c2f68b2bdeb98a6216b5218a89417d4d95cddce431aaca2f74b45b",
        bytes=2_369_918_881,
        data_role="training",
        producer_experiment="k562_atlas_slim_materialization",
        producer_variant="canonical",
        producer_run_id="01M2V09AYNNNSA244ENZHKSMP8",
        producer_stage="build_slim_atlas",
        producer_artifact="slim_atlas",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "d28c8f4b6d67c57071d0b384636a346657a4fef2d08083b3aaf5d806d35e3cd0/"
            "experiments/k562_atlas_slim_materialization/runs/canonical/"
            "01M2V09AYNNNSA244ENZHKSMP8/artifacts/build_slim_atlas/"
            "slim_atlas/K562_essential_slim_log1p.h5ad"
        ),
    ),
    CanonicalArtifact(
        name="control_program_panel",
        path=Path(
            "inputs/response_target_dependencies/control_program_gene_panel.json"
        ),
        sha256="c0729676cdc654eb5c8eec8d85b59d096a01052cb5c38df363bf26fb91c29cdf",
        bytes=2_137_289,
        data_role="training",
        producer_experiment="k562_gene_panel_build_from_verified_sources",
        producer_variant="canonical",
        producer_run_id="01M2TYYMVY4HSXDTP8DBV1XAK1",
        producer_stage="build_gene_panels",
        producer_artifact="control_program_panel",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "d084f34daec14aae5ea214e988ab6220ea5aeb111d574d3d49cd3a5a9bb6e81b/"
            "experiments/k562_gene_panel_build_from_verified_sources/runs/"
            "canonical/01M2TYYMVY4HSXDTP8DBV1XAK1/artifacts/build_gene_panels/"
            "control_program_panel/control_program_gene_panel.json"
        ),
    ),
    CanonicalArtifact(
        name="response_program_panel",
        path=Path(
            "inputs/response_target_dependencies/response_program_gene_panel.json"
        ),
        sha256="6f8a03ed0a19d704c788793e1e3af8358799c5addd5ef8fafb2f77236d0c455b",
        bytes=1_074_063,
        data_role="training",
        producer_experiment="k562_gene_panel_build_from_verified_sources",
        producer_variant="canonical",
        producer_run_id="01M2TYYMVY4HSXDTP8DBV1XAK1",
        producer_stage="build_gene_panels",
        producer_artifact="response_program_panel",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "d084f34daec14aae5ea214e988ab6220ea5aeb111d574d3d49cd3a5a9bb6e81b/"
            "experiments/k562_gene_panel_build_from_verified_sources/runs/"
            "canonical/01M2TYYMVY4HSXDTP8DBV1XAK1/artifacts/build_gene_panels/"
            "response_program_panel/response_program_gene_panel.json"
        ),
    ),
    CanonicalArtifact(
        name="control_program_bank",
        path=Path("inputs/response_target_dependencies/control_program_bank.npz"),
        sha256="4432d031f609bfa6a5a6aa2d23194da26d1bbd83d3c7dc5106143a70469c2104",
        bytes=3_695_969,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_verified_sources",
        producer_variant="canonical",
        producer_run_id="01M2V0V06GZ7NXV90YA6W0S9J8",
        producer_stage="build_control_program_bank",
        producer_artifact="control_program_bank",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "b21532bd1c754b5839cd5f110b8ca73fd12c0a93b7a189b6c72ef5f6d6152631/"
            "experiments/k562_response_reconstruction_from_verified_sources/runs/"
            "canonical/01M2V0V06GZ7NXV90YA6W0S9J8/artifacts/"
            "build_control_program_bank/control_program_bank/programs/"
            "control_program_bank.npz"
        ),
    ),
    CanonicalArtifact(
        name="control_program_bank_metadata",
        path=Path("inputs/response_target_dependencies/control_program_bank.json"),
        sha256="b856eee81ec91e767ddc88be41edb10aa84f4b05cb12f04f622e9f154c12833b",
        bytes=3_112,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_verified_sources",
        producer_variant="canonical",
        producer_run_id="01M2V0V06GZ7NXV90YA6W0S9J8",
        producer_stage="build_control_program_bank",
        producer_artifact="control_program_bank_metadata",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "b21532bd1c754b5839cd5f110b8ca73fd12c0a93b7a189b6c72ef5f6d6152631/"
            "experiments/k562_response_reconstruction_from_verified_sources/runs/"
            "canonical/01M2V0V06GZ7NXV90YA6W0S9J8/artifacts/"
            "build_control_program_bank/control_program_bank_metadata/programs/"
            "control_program_bank.json"
        ),
    ),
    CanonicalArtifact(
        name="control_state",
        path=Path("inputs/control_state/control_state.npz"),
        sha256="628257953c3d2b61948d2e7ccf5603b03da0f48d1536521e5f57dc20d9ca2dca",
        bytes=15_841_336,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_control_state_projection",
        producer_artifact="control_state",
        provenance_source=CONTROL_STATE_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "9857d0118f73b970a77b093bcabb2b9f840030eebcb63eeeec0f2f5676c9c319/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_control_state_projection/control_state/control_state/control_state.npz"
        ),
    ),
    CanonicalArtifact(
        name="control_state_metadata",
        path=Path("inputs/control_state/control_state.json"),
        sha256="539b98078353c40324529e41e81b0b078176e0ea8f971087a2313ee9c2634284",
        bytes=1_900,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_control_state_projection",
        producer_artifact="control_state_metadata",
        provenance_source=CONTROL_STATE_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "9857d0118f73b970a77b093bcabb2b9f840030eebcb63eeeec0f2f5676c9c319/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_control_state_projection/control_state_metadata/control_state/"
            "control_state.json"
        ),
    ),
    CanonicalArtifact(
        name="perturbation_splits",
        path=Path("inputs/splits/perturbation_splits.json"),
        sha256="3428e2a5b29bc9a7299cd1334e6acb260dbfb95a09bd79b6ea34d233c250949c",
        bytes=27_192,
        data_role="training",
        producer_experiment="k562_perturbation_split_source",
        producer_variant="canonical",
        producer_run_id="01M2TYYAW133YRDEYQQCAR21PS",
        producer_stage="download_perturbation_splits",
        producer_artifact="perturbation_splits",
        provenance_source=CONTROL_STATE_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "7aae9b16623833f6b15bc87315cad6e6289b2a0cfaf28fe06625679a400f6d26/"
            "experiments/k562_perturbation_split_source/runs/canonical/"
            "01M2TYYAW133YRDEYQQCAR21PS/artifacts/download_perturbation_splits/"
            "perturbation_splits/splits/perturbation_splits.json"
        ),
    ),
    CanonicalArtifact(
        name="matched_control_residuals",
        path=Path("inputs/response_coordinate_inputs/matched_control_residuals.npz"),
        sha256="3e87913dc82a4c1e4089cb3b6ae3bf30352b996b448bb8f8e8d8116846dcacb3",
        bytes=98_462_145,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_matched_control_residuals",
        producer_artifact="matched_control_residuals",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "4fd8a371563bd5cc27e3dfd5d0438d3583d1f39c29086c215501305a40fe5f0f/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_matched_control_residuals/matched_control_residuals/responses/"
            "matched_control_residuals.npz"
        ),
    ),
    CanonicalArtifact(
        name="matched_control_residual_cells",
        path=Path(
            "inputs/response_coordinate_inputs/matched_control_residual_cells.npy"
        ),
        sha256="649650f335b0fb107293281794c4fb3fcfd4a6e4f0599fe8d63d9fd9ea0a84de",
        bytes=4_938_620_128,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_matched_control_residuals",
        producer_artifact="matched_control_residual_cells",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "4fd8a371563bd5cc27e3dfd5d0438d3583d1f39c29086c215501305a40fe5f0f/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_matched_control_residuals/matched_control_residual_cells/"
            "responses/matched_control_residual_cells.npy"
        ),
    ),
    CanonicalArtifact(
        name="matched_control_residuals_metadata",
        path=Path("inputs/response_coordinate_inputs/matched_control_residuals.json"),
        sha256="56f55a363756f38094d0ff533f579e0288be7282d763095b8af9c277805a365e",
        bytes=2_083,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_matched_control_residuals",
        producer_artifact="matched_control_residuals_metadata",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "4fd8a371563bd5cc27e3dfd5d0438d3583d1f39c29086c215501305a40fe5f0f/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_matched_control_residuals/matched_control_residuals_metadata/"
            "responses/matched_control_residuals.json"
        ),
    ),
    CanonicalArtifact(
        name="response_program_bank",
        path=Path("inputs/response_coordinate_inputs/response_program_bank.npz"),
        sha256="1012ac485ddc770de90c6d47cc02fa9e544001deb40cf890845d5079b5c8b73e",
        bytes=4_346_989,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_response_program_bank",
        producer_artifact="response_program_bank",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "f80f782ef1c2733980b3f3d8d2ef0776f9fa5035caa508ab0f435d2ab75fa61a/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_response_program_bank/response_program_bank/responses/"
            "response_program_bank.npz"
        ),
    ),
    CanonicalArtifact(
        name="response_program_bank_metadata",
        path=Path("inputs/response_coordinate_inputs/response_program_bank.json"),
        sha256="c9b3de9ffdf7a3541434275f70ee4ba90b134361d6a30d1e34b7ecdb378dd5df",
        bytes=1_799,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_response_program_bank",
        producer_artifact="response_program_bank_metadata",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "f80f782ef1c2733980b3f3d8d2ef0776f9fa5035caa508ab0f435d2ab75fa61a/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_response_program_bank/response_program_bank_metadata/responses/"
            "response_program_bank.json"
        ),
    ),
    CanonicalArtifact(
        name="response_coordinates",
        path=Path("inputs/response_coordinate_inputs/response_coordinates.npz"),
        sha256="088ac85cb570e1ec1339d8da25562d7722c34dd0d9adcdd2a34410aefb55a74d",
        bytes=397_357_039,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_response_coordinates",
        producer_artifact="response_coordinates",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "bcf59b655a84175f4bf11fcd51941397d3537ce31f043488c2478adc2ad1316d/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_response_coordinates/response_coordinates/responses/"
            "response_coordinates.npz"
        ),
    ),
    CanonicalArtifact(
        name="response_coordinates_metadata",
        path=Path("inputs/response_coordinate_inputs/response_coordinates.json"),
        sha256="b3275a7e192e14dd55269399673242021433cf359fe266cc7e4b8d000048f796",
        bytes=1_884,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_response_coordinates",
        producer_artifact="response_coordinates_metadata",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "bcf59b655a84175f4bf11fcd51941397d3537ce31f043488c2478adc2ad1316d/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_response_coordinates/response_coordinates_metadata/responses/"
            "response_coordinates.json"
        ),
    ),
    CanonicalArtifact(
        name="response_block_definitions",
        path=Path("inputs/response_target_dependencies/response_block_definitions.npz"),
        sha256="ba08512cc76fda72aaa64cd07f93650e95e383a72ff874ebb2d6c68594f40821",
        bytes=766_782,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_response_block_definitions",
        producer_artifact="response_block_definitions",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "01584a767e3f3251a358d12e7331114b141f4bfabd3cf4fe2c73450c6c96acf7/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_response_block_definitions/response_block_definitions/responses/"
            "response_block_definitions.npz"
        ),
    ),
    CanonicalArtifact(
        name="response_block_definitions_metadata",
        path=Path(
            "inputs/response_target_dependencies/response_block_definitions.json"
        ),
        sha256="0c6004912eba2f30b6563e70cca06d41b9a821d5c9a9e32ec9e0de1eaa2bec59",
        bytes=1_751,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_response_block_definitions",
        producer_artifact="response_block_definitions_metadata",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "01584a767e3f3251a358d12e7331114b141f4bfabd3cf4fe2c73450c6c96acf7/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_response_block_definitions/response_block_definitions_metadata/"
            "responses/response_block_definitions.json"
        ),
    ),
    CanonicalArtifact(
        name="response_target_base",
        path=Path("inputs/response_target_dependencies/response_target_base.npz"),
        sha256="c28fff73f36ccba5decd7c3d9a2617d6e75936e37842f584a3e730ca0d4eb088",
        bytes=68_571_301,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_response_target_base",
        producer_artifact="response_target_base",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "a0ca81b301f99e55787f9ae1a1050730e3a52c5cda4c60510c2f1f05a132e90f/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_response_target_base/response_target_base/responses/"
            "response_target_base.npz"
        ),
    ),
    CanonicalArtifact(
        name="response_target_base_metadata",
        path=Path("inputs/response_target_dependencies/response_target_base.json"),
        sha256="97cedaf1276e3c59ab9c1c3e009e8f32d393ec4c2a3d1972a9e90a0ec47f91cf",
        bytes=7_717,
        data_role="training",
        producer_experiment="k562_response_reconstruction_from_control_bank",
        producer_variant="canonical",
        producer_run_id="01M2VMC3EJJR13BQ5588WJY86C",
        producer_stage="build_response_target_base",
        producer_artifact="response_target_base_metadata",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "a0ca81b301f99e55787f9ae1a1050730e3a52c5cda4c60510c2f1f05a132e90f/"
            "experiments/k562_response_reconstruction_from_control_bank/runs/"
            "canonical/01M2VMC3EJJR13BQ5588WJY86C/artifacts/"
            "build_response_target_base/response_target_base_metadata/responses/"
            "response_target_base.json"
        ),
    ),
    CanonicalArtifact(
        name="ctrl19_holdout",
        path=Path("inputs/control_state/ctrl19_holdout.npz"),
        sha256="1f32b3d32fc94c566a021e670895b6f7a3c38e52b0f17a018f41ecde3a98a874",
        bytes=1_031_658,
        data_role="training",
        producer_experiment="k562_control_state_holdout",
        producer_variant="canonical",
        producer_run_id="01M2W09Z9XZE7P7PCD6NXTGBW2",
        producer_stage="predict_ctrl19_holdout",
        producer_artifact="ctrl19_holdout",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "194ac512c134ceb7fbe709f3592b7e115da7b5c8382f2f1837c180f209e89c7b/"
            "experiments/k562_control_state_holdout/runs/canonical/"
            "01M2W09Z9XZE7P7PCD6NXTGBW2/artifacts/predict_ctrl19_holdout/"
            "ctrl19_holdout/control_state/ctrl19_holdout.npz"
        ),
    ),
    CanonicalArtifact(
        name="ctrl19_holdout_metadata",
        path=Path("inputs/control_state/ctrl19_holdout.json"),
        sha256="99d4a9788bab7d99bb955ae0a67e005a7e5b3f927d737002628b96888b40c1d4",
        bytes=2_843,
        data_role="training",
        producer_experiment="k562_control_state_holdout",
        producer_variant="canonical",
        producer_run_id="01M2W09Z9XZE7P7PCD6NXTGBW2",
        producer_stage="predict_ctrl19_holdout",
        producer_artifact="ctrl19_holdout_metadata",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "194ac512c134ceb7fbe709f3592b7e115da7b5c8382f2f1837c180f209e89c7b/"
            "experiments/k562_control_state_holdout/runs/canonical/"
            "01M2W09Z9XZE7P7PCD6NXTGBW2/artifacts/predict_ctrl19_holdout/"
            "ctrl19_holdout_metadata/control_state/ctrl19_holdout.json"
        ),
    ),
    CanonicalArtifact(
        name="rotation_source_bundle",
        path=Path("inputs/regenerated/response_target_bundle.npz"),
        sha256="1a1449edfb5ad8fa84a5451c64c29502b9538df49232c1556a1cc4fefd9e434b",
        bytes=73_662_304,
        data_role="training",
        producer_experiment="k562_response_target_bundle_dynamic_control_state",
        producer_variant="canonical",
        producer_run_id="01M2W0C2Q7PDK4YSSE5SZEEHYF",
        producer_stage="build_response_target_bundle",
        producer_artifact="response_target_bundle",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "529665ea802eed55af90d43fb6d22c3a37648b0a7fba80dea4ab157606684779/"
            "experiments/k562_response_target_bundle_dynamic_control_state/runs/"
            "canonical/01M2W0C2Q7PDK4YSSE5SZEEHYF/artifacts/"
            "build_response_target_bundle/response_target_bundle/responses/"
            "response_target_bundle.npz"
        ),
    ),
    CanonicalArtifact(
        name="rotation_source_metadata",
        path=Path("inputs/regenerated/response_target_bundle.json"),
        sha256="242321eaaf77bea41c3b0b9f2555fda8c2b0cbe353c5e0ae0cfb57b85111c921",
        bytes=14_469,
        data_role="training",
        producer_experiment="k562_response_target_bundle_dynamic_control_state",
        producer_variant="canonical",
        producer_run_id="01M2W0C2Q7PDK4YSSE5SZEEHYF",
        producer_stage="build_response_target_bundle",
        producer_artifact="response_target_bundle_metadata",
        provenance_source=RESPONSE_COORDINATE_INPUT_SOURCE,
        remote_uri=(
            "gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/"
            "529665ea802eed55af90d43fb6d22c3a37648b0a7fba80dea4ab157606684779/"
            "experiments/k562_response_target_bundle_dynamic_control_state/runs/"
            "canonical/01M2W0C2Q7PDK4YSSE5SZEEHYF/artifacts/"
            "build_response_target_bundle/response_target_bundle_metadata/responses/"
            "response_target_bundle.json"
        ),
    ),
)


def canonical_artifacts() -> tuple[CanonicalArtifact, ...]:
    """Return every semantic input artifact registered for local restoration."""

    return _CANONICAL_ARTIFACTS


def artifact_by_name(name: str) -> CanonicalArtifact:
    """Return one registered artifact by semantic name."""

    by_name = {artifact.name: artifact for artifact in _CANONICAL_ARTIFACTS}
    try:
        return by_name[name]
    except KeyError as error:
        choices = ", ".join(sorted(by_name))
        raise KeyError(
            f"unknown canonical artifact {name!r}; choose one of: {choices}"
        ) from error


def _file_identity(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def _location(path: Path, source: str, artifact: CanonicalArtifact) -> ArtifactLocation:
    sha256, bytes_count = _file_identity(path)
    return ArtifactLocation(
        path=path,
        source=source,
        sha256=sha256,
        bytes=bytes_count,
        verified=sha256 == artifact.sha256 and bytes_count == artifact.bytes,
    )


def _manifest_candidates(root: Path, artifact: CanonicalArtifact) -> Iterable[Path]:
    for manifest in sorted((root / "artifacts").glob("*/manifest.json")):
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for entry in payload.get("entries", []):
            if not isinstance(entry, dict):
                continue
            if entry.get("sha256") != artifact.sha256:
                continue
            path = entry.get("path")
            if isinstance(path, str):
                yield manifest.parent / path


def _cache_candidate(root: Path, artifact: CanonicalArtifact) -> Path:
    return (
        root
        / ".viper"
        / "cache"
        / "verified-objects"
        / artifact.sha256[:2]
        / artifact.sha256
    )


def artifact_status(
    root: Path,
    artifact: CanonicalArtifact,
    *,
    extra_paths: Iterable[Path] = (),
) -> tuple[ArtifactLocation, ...]:
    """Return every local candidate for one semantic artifact."""

    candidates: list[tuple[Path, str]] = [
        (root / artifact.path, "canonical_path"),
        (_cache_candidate(root, artifact), "viper_verified_object_cache"),
    ]
    candidates.extend((path, "explicit_path") for path in extra_paths)
    candidates.extend(
        (path, "viper_artifact_bundle") for path in _manifest_candidates(root, artifact)
    )

    locations: list[ArtifactLocation] = []
    seen: set[Path] = set()
    for path, source in candidates:
        resolved = path.resolve()
        if resolved in seen or not path.exists() or not path.is_file():
            continue
        seen.add(resolved)
        locations.append(_location(path, source, artifact))
    return tuple(locations)


def materialize_artifact(
    root: Path,
    artifact: CanonicalArtifact,
    *,
    extra_paths: Iterable[Path] = (),
) -> Path:
    """Copy one verified candidate to the artifact's canonical local path."""

    locations = artifact_status(root, artifact, extra_paths=extra_paths)
    verified = [location for location in locations if location.verified]
    if not verified:
        raise FileNotFoundError(
            f"{artifact.name} is not available locally; expected sha256="
            f"{artifact.sha256} bytes={artifact.bytes} path={artifact.path}"
        )

    target = root / artifact.path
    source = verified[0].path
    if target.exists():
        current = _location(target, "canonical_path", artifact)
        if current.verified:
            return target
        raise FileExistsError(f"canonical artifact path has different bytes: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target
