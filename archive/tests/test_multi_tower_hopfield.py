"""Unit tests for Modular Multi-Tower Prior Hopfield Architecture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from viper.authoring import input as viper_input

from rico.domain.hopfield import HopfieldArrays
from rico.domain.multi_tower_hopfield import (
    PRIOR_NAMES,
    MultiTowerHopfieldInferenceConfig,
    MultiTowerHopfieldNetwork,
    MultiTowerHopfieldTrainingConfig,
    load_multi_tower_hopfield_inputs,
    predict_multi_tower_hopfield,
    train_multi_tower_model,
)
from rico.experiments.multi_tower_hopfield import (
    MultiTowerHopfieldSources,
    declare_multi_tower_hopfield_experiment,
)


def test_multi_tower_architecture_shapes() -> None:
    """Test MultiTowerHopfieldNetwork forward retrieval in all 3 fusion modes."""
    prior_dims = {
        "gene_family": 50,
        "protein_domains": 20,
        "subcellular": 10,
        "corum": 15,
        "pathway_hallmark": 5,
        "ppi_spectral": 15,
        "joung_tfatlas": 30,
    }
    core_dim = 84
    batch_q = 10
    batch_m = 20
    val_dim = 500

    query_core = torch.randn(batch_q, core_dim)
    query_priors = {k: torch.randn(batch_q, d) for k, d in prior_dims.items()}

    memory_core = torch.randn(batch_m, core_dim)
    memory_priors = {k: torch.randn(batch_m, d) for k, d in prior_dims.items()}
    memory_values = torch.randn(batch_m, val_dim)

    for mode in ("hierarchical", "joint", "flat"):
        model = MultiTowerHopfieldNetwork(
            prior_dims=prior_dims,
            core_dim=core_dim,
            tower_dim=32,
            tower_hidden=64,
            prior_latent_dim=16,
            encoder_hidden=64,
            latent_dim=32,
            fusion_mode=mode,  # pyright: ignore[reportArgumentType]
        )
        model.eval()
        with torch.no_grad():
            preds, weights, logits = model.forward_retrieval(
                query_core,
                query_priors,
                memory_core,
                memory_priors,
                memory_values,
                temperature=0.04,
                topk=5,
                mask_self=False,
            )
            assert preds.shape == (batch_q, val_dim)
            assert weights.shape == (batch_q, batch_m)
            assert logits.shape == (batch_q, batch_m)
            # Check weights are non-negative and sum to 1
            assert torch.all(weights >= 0.0)
            assert torch.allclose(weights.sum(dim=1), torch.ones(batch_q), atol=1e-5)


def test_multi_tower_input_loader() -> None:
    """Test load_multi_tower_hopfield_inputs on repository inputs."""
    root = Path.cwd()
    inputs_dir = root / "inputs/regenerated"
    if not (inputs_dir / "core83.npz").exists():
        pytest.skip("Repository inputs not found in current directory")

    catalog_priors = [name for name in PRIOR_NAMES if name != "ctrl_cluster_prob"]
    priors_paths = {name: inputs_dir / f"priors/{name}.npz" for name in catalog_priors}
    ctrl19_path = inputs_dir / "ctrl19_holdout.npz" if (inputs_dir / "ctrl19_holdout.npz").exists() else None
    core_features, prior_features, arrays = load_multi_tower_hopfield_inputs(
        gene_catalog_path=inputs_dir / "gene_catalog.json",
        core83_path=inputs_dir / "core83.npz",
        priors_paths=priors_paths,
        ctrl19_holdout_path=ctrl19_path,
        response_targets_path=inputs_dir / "response_target_bundle.npz",
        response_targets_metadata_path=inputs_dir / "response_target_bundle.json",
    )

    assert set(core_features.keys()) == {"fit", "tune", "hold"}
    assert core_features["fit"].shape == (1427, 84)
    assert core_features["tune"].shape == (357, 84)
    assert core_features["hold"].shape == (273, 84)

    expected_priors = list(catalog_priors) + (["ctrl_cluster_prob"] if ctrl19_path else [])
    assert set(prior_features.keys()) == set(expected_priors)
    for name in expected_priors:
        assert prior_features[name]["fit"].shape[0] == 1427
        assert prior_features[name]["tune"].shape[0] == 357
        assert prior_features[name]["hold"].shape[0] == 273

    assert arrays.matched_delta["fit"].shape == (1427, 5000)
    assert arrays.matched_delta["tune"].shape == (357, 5000)
    assert arrays.gene_shift["hold"].shape == (273, 5000)


def test_multi_tower_training_and_inference_synthetic(tmp_path: Path) -> None:
    """Test train_multi_tower_model and predict_multi_tower_hopfield with synthetic data."""
    prior_dims = {
        "gene_family": 16,
        "protein_domains": 8,
        "subcellular": 4,
        "corum": 8,
        "pathway_hallmark": 4,
        "ppi_spectral": 8,
        "joung_tfatlas": 16,
    }
    core_dim = 84
    n_fit = 30
    n_tune = 10
    n_hold = 5
    n_genes = 50
    n_coeff = 210

    core_features = {
        "fit": np.random.randn(n_fit, core_dim).astype(np.float32),
        "tune": np.random.randn(n_tune, core_dim).astype(np.float32),
        "hold": np.random.randn(n_hold, core_dim).astype(np.float32),
    }
    prior_features = {
        name: {
            "fit": np.random.randn(n_fit, d).astype(np.float32),
            "tune": np.random.randn(n_tune, d).astype(np.float32),
            "hold": np.random.randn(n_hold, d).astype(np.float32),
        }
        for name, d in prior_dims.items()
    }
    arrays = HopfieldArrays(
        feature=core_features,
        coefficient={
            "fit": np.random.randn(n_fit, n_coeff).astype(np.float32),
            "tune": np.random.randn(n_tune, n_coeff).astype(np.float32),
            "hold": np.random.randn(n_hold, n_coeff).astype(np.float32),
        },
        matched_delta={
            "fit": np.random.randn(n_fit, n_genes).astype(np.float32),
            "tune": np.random.randn(n_tune, n_genes).astype(np.float32),
            "hold": np.random.randn(n_hold, n_genes).astype(np.float32),
        },
        gene_shift={
            "fit": np.zeros((n_fit, n_genes), dtype=np.float32),
            "tune": np.zeros((n_tune, n_genes), dtype=np.float32),
            "hold": np.zeros((n_hold, n_genes), dtype=np.float32),
        },
        perturbations={
            "fit": np.array([f"fit_{i}" for i in range(n_fit)]),
            "tune": np.array([f"tune_{i}" for i in range(n_tune)]),
            "hold": np.array([f"hold_{i}" for i in range(n_hold)]),
        },
        genes=np.array([f"gene_{i}" for i in range(n_genes)]),
        response_decoder=np.zeros((n_genes, n_coeff), dtype=np.float32),
        response_rotation=np.eye(n_coeff, dtype=np.float32),
        bundle_digest="mock_digest",
        response_target_bundle_id="mock_bundle",
        source_digests={},
    )

    model = MultiTowerHopfieldNetwork(
        prior_dims=prior_dims,
        core_dim=core_dim,
        tower_dim=16,
        tower_hidden=32,
        prior_latent_dim=16,
        encoder_hidden=32,
        latent_dim=16,
        fusion_mode="hierarchical",
    )
    config = MultiTowerHopfieldTrainingConfig(
        fusion_mode="hierarchical",
        epochs=3,
        monitor_interval=1,
        bank_rank=10,
        target_topk=10,
        bank_posterior_topk=10,
    )
    trained_model, history, best_epoch, metrics, opt_state = train_multi_tower_model(
        model=model,
        core_features=core_features,
        prior_features=prior_features,
        arrays=arrays,
        config=config,
        device=torch.device("cpu"),
        checkpoint_directory=tmp_path / "checkpoints",
    )

    assert len(history) == 3
    assert best_epoch >= 1
    assert "best_tune_correlation" in metrics

    # Test inference
    inf_config = MultiTowerHopfieldInferenceConfig(topk=5, temperature=0.04)
    preds, att = predict_multi_tower_hopfield(
        model=trained_model,
        core_features=core_features,
        prior_features=prior_features,
        arrays=arrays,
        config=inf_config,
        device=torch.device("cpu"),
    )
    assert preds["fit"].shape == (n_fit, n_genes)
    assert preds["tune"].shape == (n_tune, n_genes)
    assert preds["hold"].shape == (n_hold, n_genes)
    assert "hold" in att


def test_multi_tower_experiment_declaration() -> None:
    """Test experiment declaration builds valid VIPER draft with all variants."""
    sources = MultiTowerHopfieldSources(
        gene_catalog=viper_input("gene_catalog", path="inputs/regenerated/gene_catalog.json", data_role="training"),
        core83=viper_input("core83", path="inputs/regenerated/core83.npz", data_role="training"),
        gene_family=viper_input("gene_family", path="inputs/regenerated/priors/gene_family.npz", data_role="training"),
        protein_domains=viper_input("protein_domains", path="inputs/regenerated/priors/protein_domains.npz", data_role="training"),
        subcellular=viper_input("subcellular", path="inputs/regenerated/priors/subcellular.npz", data_role="training"),
        corum=viper_input("corum", path="inputs/regenerated/priors/corum.npz", data_role="training"),
        pathway_hallmark=viper_input("pathway_hallmark", path="inputs/regenerated/priors/pathway_hallmark.npz", data_role="training"),
        ppi_spectral=viper_input("ppi_spectral", path="inputs/regenerated/priors/ppi_spectral.npz", data_role="training"),
        joung_tfatlas=viper_input("joung_tfatlas", path="inputs/regenerated/priors/joung_tfatlas.npz", data_role="training"),
        response_targets=viper_input("response_targets", path="inputs/regenerated/response_target_bundle.npz", data_role="training"),
        response_targets_metadata=viper_input("response_targets_metadata", path="inputs/regenerated/response_target_bundle.json", data_role="training"),
        global_control_scoring_truth=viper_input("scoring_truth", path="inputs/regenerated/global_control_scoring_truth.npz", data_role="benchmark"),
    )

    exp = declare_multi_tower_hopfield_experiment(sources, device="cpu")
    assert exp.experiment_id == "k562_multi_tower_hopfield"
    assert len(exp.variants) == 8
    variant_ids = list(exp.variants.keys())
    assert "variant_hierarchical_fusion" in variant_ids
    assert "variant_joint_fusion" in variant_ids
    assert "variant_flat_uncompressed" in variant_ids
    assert "variant_sweep_temp_sharp" in variant_ids
    assert "variant_sweep_high_lr" in variant_ids

