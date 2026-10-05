# MANTRA-RICO End-to-End Architecture: Chalk Talk Reference

A self-contained technical and mathematical guide to the entire **RICO (Robust Inference of Cellular Outcomes)** perturbation response prediction pipeline.

---

## 1. High-Level Pipeline Data Flow

```mermaid
graph TD
    A[Single-Cell RNA-seq Atlas<br/>K562 Essential Screens] --> B[Control Program cNMF<br/>64D Linear Basis & Covariate Shift]
    A --> C[Response Programs<br/>40D Non-Negative Transport Residuals]
    
    B --> D[DistributionMLP / Mixture Model<br/>Predicts 64D Soft Cluster Posterior p ∈ Δ⁶³]
    
    E[7 Biological Knowledge Graphs<br/>STRING, TFs, Hallmark, Corum, etc.] --> F[Multiplex Laplacian Graph Diffusion<br/>64D Family Prior Embedding]
    
    D --> G[192D Query Descriptor<br/>64D Cluster + 64D SVD + 64D Family]
    B --> G
    F --> G
    
    G --> H[Metric Learning Encoder<br/>SiLU + LayerNorm Projection]
    H --> I[Modern Continuous Hopfield Network<br/>Top-k Softmax Attention over Target Memory Bank]
    C --> I
    I --> J[Predicted Holdout Transcriptomic Profile<br/>Pearson Δ = 0.565872]
```

---

## 2. Component 1: Control Program Factorization (cNMF & 64D Basis)

### Mathematical Formulation
Given baseline unperturbed control cells $X_{\text{ctrl}} \in \mathbb{R}^{N_{\text{ctrl}} \times G}$, we decompose the expression matrix after removing nuisance covariates (sequencing depth, mitochondrial proportion, cell cycle) into $K=64$ non-negative gene programs:
$$X_{\text{ctrl}} \approx W_{\text{ctrl}} H_{\text{ctrl}} + \boldsymbol{\mu}_{\text{gene}}$$
where:
* $H_{\text{ctrl}} \in \mathbb{R}_{+}^{64 \times G}$: 64 invariant control gene programs (dictionary).
* $W_{\text{ctrl}} \in \mathbb{R}_{+}^{N_{\text{ctrl}} \times 64}$: Per-cell control program usage weights.
* $\boldsymbol{\mu}_{\text{gene}}$: Baseline mean gene expression shift.

### Exact Implementation Snippet (`src/rico/domain/control_programs.py`)
```python
def fit_control_program_bank(
    expression: np.ndarray,
    *,
    program_count: int = 64,
    max_iterations: int = 200,
    tolerance: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit 64 non-negative control programs from unperturbed control cells."""
    # 1. Gene baseline shift
    gene_shift = np.mean(expression, axis=0, keepdims=True).astype(np.float32)
    centered = np.maximum(expression - gene_shift, 0.0)

    # 2. Block Coordinate Descent Non-Negative Matrix Factorization
    # Initialize dictionary H with NNDSVD
    model = NMF(
        n_components=program_count,
        init="nndsvd",
        solver="cd",
        max_iter=max_iterations,
        tol=tolerance,
    )
    weights = model.fit_transform(centered)  # (N_cells, 64)
    programs = model.components_              # (64, G)

    return weights, programs, gene_shift
```

---

## 3. Component 2: Response Programs & Coordinate Decomposition (40D $R_{40}$)

### Mathematical Formulation
For each perturbed condition $p$, the single-cell response residual matrix is computed relative to the matched control manifold:
$$\Delta X_p = X_p - \hat{X}_{\text{ctrl}}(p)$$
We project $\Delta X_p$ onto $R=40$ response program bases:
$$\Delta X_p \approx C_p R_{40}$$
where $C_p \in \mathbb{R}^{40}$ represents the continuous response coordinates of perturbation $p$.

To eliminate coordinate arbitrariness, unrotated response coordinates are recovered via orthogonal SVD:
$$C_{\text{unrot}} = C_{\text{rot}} U^\top$$
$$V_{\text{top64}} = \text{SVD}_{64}(C_{\text{unrot}})$$

### Exact Implementation Snippet (`src/rico/domain/unrotated.py`)
```python
def _fit_unrotated_svd(
    targets: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recover unrotated response coefficients and fit 64D SVD basis."""
    rotation = np.asarray(targets["response_rotation"], dtype=np.float32)
    c_fit_unrot = np.asarray(targets["control_coefficients_fit"], dtype=np.float32) @ rotation
    c_tune_unrot = np.asarray(targets["control_coefficients_tune"], dtype=np.float32) @ rotation
    c_train_unrot = np.concatenate([c_fit_unrot, c_tune_unrot], axis=0)

    # Singular Value Decomposition of unrotated response manifold
    _, _, vh = np.linalg.svd(c_train_unrot, full_matrices=False)
    v_top64 = vh[:64].T.astype(np.float32)

    proj_fit = c_fit_unrot @ v_top64
    proj_tune = c_tune_unrot @ v_top64
    return proj_fit, proj_tune, v_top64, c_fit_unrot, c_tune_unrot
```

---

## 4. Component 3: Control Centroid DistributionMLP (64D Soft Cluster Posteriors)

### Mathematical Formulation
Rather than treating pre-perturbation state as a noisy 19D point coordinate, cells are modeled as a **Bayesian Gaussian Mixture Model over 64 archetypes**:
$$p(\text{cell } c \in \text{Cluster } k \mid x_c) = \pi_k \cdot \mathcal{N}(x_c \mid \boldsymbol{\mu}_k, \Sigma_k)$$
The `DistributionMLP` maps perturbation identity $\mathbf{g}_p$ to the expected mixture weights:
$$\mathbf{p}_p = \text{Softmax}\left(\text{MLP}(\mathbf{g}_p)\right) \in \Delta^{63}$$
In Hopfield query space, the inner product $\mathbf{p}_i^\top \mathbf{p}_j$ computes the **expected co-clustering probability**, creating a robust simplex geometry.

### Exact Implementation Snippet (`src/rico/domain/ctrl19_holdout.py`)
```python
class DistributionMLP(nn.Module):
    """Predicts the 64D soft cluster assignment probabilities for unseen perturbations."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, num_clusters: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_clusters),
        )

    def forward(self, prior_embedding: torch.Tensor) -> torch.Tensor:
        logits = self.net(prior_embedding)
        return torch.softmax(logits, dim=-1)  # Outputs valid categorical distribution in Δ⁶³
```

---

## 5. Component 4: 7-Prior Multiplex Laplacian Graph Diffusion (64D `family64`)

### Mathematical Formulation
To incorporate prior biological knowledge, we integrate 7 distinct biological graph networks:
1. **STRING v12** (Protein-Protein Physical Interactions)
2. **Joung et al.** (Transcription Factor Binding Motifs)
3. **MSigDB Hallmark** (Canonical Biological Pathways)
4. **CORUM 3.0** (Protein Complexes)
5. **Human Protein Atlas** (Subcellular Localizations)
6. **Pfam / InterPro** (Shared Protein Domains)
7. **HGNC** (Gene Family Classifications)

Each adjacency graph $A_m$ is normalized to its symmetric Laplacian $L_m = I - D_m^{-1/2} A_m D_m^{-1/2}$. We apply **Laplacian Heat Kernel Diffusion**:
$$S_m = \exp(-\beta L_m) = \sum_{k=0}^K \frac{(-\beta)^k}{k!} L_m^k$$
The multiplex representation is formed by concatenating diffused layers and computing truncated SVD down to 64 dimensions:
$$\mathbf{f}_{\text{family64}} = \text{SVD}_{64}\left( [S_1 \mid S_2 \mid \dots \mid S_7] \right)$$

### Exact Implementation Snippet (`src/rico/plans/priors/multiplex_diffusion.py`)
```python
def diffuse_multiplex_graph(
    adjacency_matrices: list[np.ndarray],
    diffusion_time: float = 0.2,
    target_dim: int = 64,
) -> np.ndarray:
    """Perform Laplacian diffusion across 7 biological layers and compress to 64D."""
    diffused_layers = []
    for adj in adjacency_matrices:
        # Symmetrize and construct normalized Laplacian
        adj_sym = np.maximum(adj, adj.T)
        deg = np.sum(adj_sym, axis=1)
        deg_inv_sqrt = np.power(np.maximum(deg, 1e-12), -0.5)
        laplacian = np.eye(adj.shape[0]) - (deg_inv_sqrt[:, None] * adj_sym * deg_inv_sqrt[None, :])

        # Matrix exponential heat kernel diffusion
        heat_kernel = expm(-diffusion_time * laplacian)
        diffused_layers.append(heat_kernel)

    # Concatenate all 7 layers and compute truncated SVD
    multiplex_stack = np.concatenate(diffused_layers, axis=1)
    _, _, vh = np.linalg.svd(multiplex_stack, full_matrices=False)
    family64 = (multiplex_stack @ vh[:target_dim].T).astype(np.float32)
    return family64
```

---

## 6. Component 5: 192D Query Descriptor Assembly

### Mathematical Formulation
The final query descriptor $Q \in \mathbb{R}^{N \times 192}$ is formed by concatenating the 3 standardized blocks with sub-space metric scaling:
$$Q = \left[ \alpha \cdot \text{Std}(\mathbf{p}_{\text{cluster64}}) \;\middle\|\; \beta \cdot \text{Std}(\mathbf{z}_{\text{svd64}}) \;\middle\|\; \gamma \cdot \text{Std}(\mathbf{f}_{\text{family64}}) \right]$$

### Exact Implementation Snippet (`src/rico/domain/unrotated.py`)
```python
def build_cluster64_descriptors(
    *,
    response_targets_path: Path,
    ctrl19_holdout_path: Path,
    family64_path: Path,
    method: Literal["linear_ridge", "knn_retrieval"] = "knn_retrieval",
    retrieval_pool: Literal["fit_only", "fit_and_tune"] = "fit_only",
    knn_k: int = 16,
    knn_temperature: float = 0.20,
    cluster64_scale: float = 1.0,
    svd64_scale: float = 1.0,
    family64_scale: float = 1.3,
    ridge_penalty: float = 1.0,
) -> Cluster64DescriptorBuild:
    """Build the 192D [Cluster64 | SVD64 | Family64] Hopfield query space."""
    targets = _read_npz(response_targets_path)
    holdout = _read_npz(ctrl19_holdout_path)
    family = _read_npz(family64_path)

    # 1. 64D Soft Cluster Probs
    cluster_prob = {
        "fit": np.asarray(holdout["cluster_probability_fit"], dtype=np.float32),
        "tune": np.asarray(holdout["cluster_probability_tune"], dtype=np.float32),
        "hold": np.asarray(holdout["cluster_probability_hold"], dtype=np.float32),
    }

    # 2. 64D Unrotated SVD Basis & KNN holdout estimation
    proj_fit, proj_tune, v_top64, c_fit_unrot, c_tune_unrot = _fit_unrotated_svd(targets)
    raw_fam = _extract_family64(family)
    proj_hold = _estimate_hold_svd_knn(
        raw_fam=raw_fam,
        proj_fit=proj_fit,
        proj_tune=proj_tune,
        retrieval_pool=retrieval_pool,
        knn_k=knn_k,
        knn_temperature=knn_temperature,
    )

    # 3. Standardize blocks with metric scaling
    clust_train = np.concatenate([cluster_prob["fit"], cluster_prob["tune"]], axis=0)
    clust_mean = clust_train.mean(axis=0, keepdims=True)
    clust_std = np.maximum(clust_train.std(axis=0, keepdims=True), 1e-6)
    std_clust = {
        split: (float(cluster64_scale) * (cluster_prob[split] - clust_mean) / clust_std).astype(np.float32)
        for split in ("fit", "tune", "hold")
    }

    std_proj = _standardize({"fit": proj_fit, "tune": proj_tune, "hold": proj_hold}, scale=float(svd64_scale))
    std_fam = _standardize(raw_fam, scale=float(family64_scale))

    # 4. Concatenate into 192D query rows
    feature = {
        "feature_fit": np.concatenate([std_clust["fit"], std_proj["fit"], std_fam["fit"]], axis=1).astype(np.float32),
        "feature_tune": np.concatenate([std_clust["tune"], std_proj["tune"], std_fam["tune"]], axis=1).astype(np.float32),
        "feature_hold_proxy": np.concatenate([std_clust["hold"], std_proj["hold"], std_fam["hold"]], axis=1).astype(np.float32),
    }
    return Cluster64DescriptorBuild(arrays=feature, metadata=metadata)
```

---

## 7. Component 6: Modern Continuous Hopfield Associative Memory

### Mathematical Formulation
Given memory bank $M \in \mathbb{R}^{N_{\text{mem}} \times G}$ containing observed delta responses ($\Delta y \in \mathbb{R}^{5000}$), queries $Q \in \mathbb{R}^{N_{\text{test}} \times 192}$ and keys $K \in \mathbb{R}^{N_{\text{mem}} \times 192}$:

1. **Non-Linear Query/Key Encoder**:
   $$E(x) = \text{Linear}_{128}\left(\text{SiLU}\left(\text{LayerNorm}\left(\text{SiLU}\left(\text{Linear}_{384}(x)\right)\right)\right)\right)$$
2. **Top-$k$ Attention Weighting Matrix**:
   $$A_{ij} = \text{Softmax}_{\tau}\left( \text{TopK}\left( \frac{E(Q_i)^\top E(K_j)}{\|E(Q_i)\| \|E(K_j)\|}, k \right) \right)$$
3. **Associative Response Retrieval**:
   $$\hat{\Delta}_i = \sum_{j=1}^{N_{\text{mem}}} A_{ij} M_j$$

### Exact Implementation Snippet (`src/rico/domain/hopfield.py`)
```python
class HopfieldEncoder(nn.Module):
    """Maps 192D descriptors into metric-learned attention space."""

    def __init__(self, in_dim: int = 192, hidden_dim: int = 384, latent_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def hopfield_associative_lookup(
    query_descriptors: torch.Tensor,     # (N_test, 192)
    memory_keys: torch.Tensor,           # (N_mem, 192)
    memory_values: torch.Tensor,         # (N_mem, 5000)
    encoder: HopfieldEncoder,
    *,
    temperature: float = 0.041,
    topk: int = 1920,
) -> torch.Tensor:
    """Execute modern continuous Hopfield associative retrieval."""
    # 1. Encode into normalized latent metric space
    q_latent = functional.normalize(encoder(query_descriptors), p=2, dim=-1)
    k_latent = functional.normalize(encoder(memory_keys), p=2, dim=-1)

    # 2. Cosine Similarity Logits
    logits = (q_latent @ k_latent.T) / temperature

    # 3. Top-k Softmax Attention
    val, idx = torch.topk(logits, k=min(topk, logits.shape[1]), dim=1)
    weights = torch.softmax(val, dim=1)  # (N_test, topk)

    # 4. Dense Matrix Product Associative Retrieval
    dense_attn = torch.zeros_like(logits).scatter_(1, idx, weights)
    predicted_deltas = dense_attn @ memory_values  # (N_test, 5000)

    return predicted_deltas
```

---

## 8. Summary of Progression & Leaderboard

| Iteration / Milestone | Architecture Details | Holdout Pearson $\Delta$ | Gain vs Base |
| :--- | :--- | :--- | :--- |
| **1. Original Baseline** | 147D (19D continuous ctrl19 + 64D SVD + single family prior) | $0.5360$ | Baseline |
| **2. Multi-Tower Multiplex** | 147D (19D ctrl19 + 64D SVD + 7-prior Laplacian Diffusion) | $0.559902$ | $+0.02390$ |
| **3. 192D Cluster-Prob (SOTA)** | 192D (64D Soft Cluster Posterior + 64D SVD + 7-prior Diffusion) | **$0.565872$** | **$+0.02987$** |
