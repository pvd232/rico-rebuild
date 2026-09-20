# RICO: Technical & Mathematical Reference

A self-contained technical and mathematical guide to the entire **RICO (Robust Inference of Cellular Outcomes)** perturbation response prediction pipeline.

---

## 1. High-Level Pipeline Data Flow

```mermaid
flowchart TD
    %% Stage 1: Upstream Single-Cell Atlas & Factorization
    Atlas["Single-Cell scRNA-seq Atlas<br/>(K562 Essential Screens)"] --> QC["QC & Normalization<br/>(5-MAD, log1p cp10k, IEG Residuals)"]
    QC --> Resp["Response Manifold<br/>(210D Basis R₂₁₀)"]
    QC --> cNMF["Control cNMF<br/>(64D Program Basis)"]
    Graphs["6 Biological Knowledge Graphs<br/>(STRING, Hallmark, CORUM, HPA, Pfam, HGNC)"] --> Diff["Multiplex Graph Diffusion<br/>(64D Prior Embeddings)"]

    %% Stage 2: Biological Priors & Query Assembly
    cNMF --> MLP["DistributionMLP<br/>(64D Cluster Posterior p ∈ Δ⁶³)"]
    Resp -.-> Desc["192D Query Descriptor<br/>[α·Clust64 + β·SVD64 + γ·Prior64]"]
    MLP --> Desc
    Diff --> Desc

    %% Stage 3: Associative Memory Retrieval
    Desc --> Metric["Metric Learning Encoder<br/>(Dual KL Divergence Alignment)"]
    Metric --> Hopfield["Adaptive Uncertainty Hopfield Memory<br/>(Sigmoidal Temp τ ∈ [0.052, 0.30])"]
    Resp --> Hopfield

    %% Stage 4: Multi-Prior & Residual Calibration
    Resp --> DualSpace["Dual-Space Basis Projection<br/>ŷ_basis = c_pred·R₂₁₀ᵀ + shift<br/>μ(p) ∈ [0.25, 0.65]"]
    Diff --> PriorGate["Graph Diffusion Subspace Prior<br/>(Ridge λ=50, Gate w=0.30)"]
    Desc --> ResRidge["192D Residual Ridge<br/>(Ridge λ=15k, Weight w=0.15)"]
    
    Hopfield --> DualSpace
    DualSpace --> Fusion["Confidence-Gated Fusion Layer<br/>ŷ_fused = (1-g)ŷ_dual + g·ŷ_prior + w_res·r̂"]
    PriorGate --> Fusion
    ResRidge --> Fusion
    
    Fusion --> Shrink["Empirical Bayes SNR Variance Calibration<br/>w_SNR = (σ² / (σ² + 0.35·σ²_med))^0.40"]
    Shrink --> SOTA["Canonical SOTA v6 Prediction Readout<br/>(Holdout Pearson Δ = 0.575361 | Q4 = 0.7890)"]
```

---

## 2. Component 1: Single-Cell Quality Control, Normalization & Feature Selection

Before matrix factorization, raw single-cell sequencing count matrices $C \in \mathbb{N}^{N \times G}$ undergo robust quality control, depth normalization, nuisance covariate removal, and feature selection.

```
Raw Reads / UMIs (C ∈ ℕ^{N × G})
  │
  ├─► [1] 5-MAD Adaptive Filtering (Counts, Genes, Top20%, Mito% ≤ 15%)
  │
  ├─► [2] log1p_cp10k Normalization (Scale to 10,000 counts + log(1+x))
  │
  ├─► [3] IEG & Mito Residualization (Regress FOS/JUN stress + mito depth)
  │
  └─► [4] Highly Variable Gene (HVG) Selection (Top 5,000 dispersion genes)
```

### A. 5-MAD Adaptive Outlier Quality Control
Data-driven outlier rejection is performed using **5 Median Absolute Deviations (5-MAD)** around the median:
$$\text{MAD}(z) = \text{median}\left(|z - \text{median}(z)|\right)$$

Symmetric acceptance intervals $[\text{median} - 5 \cdot \text{MAD}, \; \text{median} + 5 \cdot \text{MAD}]$ are evaluated across 4 metrics:
1. **$\log(1 + \text{Total UMI Counts})$**: Filters low-depth empty droplets and ambient RNA debris (lower tail) and unresolvable cell doublets/multiplets (upper tail).
2. **$\log(1 + \text{Detected Genes})$**: Filters low-complexity degraded cells (lower tail) and multiplets (upper tail).
3. **$\text{Top-20 Gene Count Percentage}$**: Percentage of total cellular counts consumed by the 20 most abundant transcripts.
4. **$\text{Mitochondrial UMI Percentage}$**: High mitochondrial reads mark ruptured cells with cytoplasmic mRNA leakage. Standard 5-MAD filtering is combined with a ceiling constraint of $\text{Mito} \le 15.0\%$.

### B. $\log1\text{p\_cp}10\text{k}$ Depth Normalization
Cells are normalized to a standardized library size of **10,000 Counts Per Cell (CP10k)**:
$$\text{CP10k}(C_{cg}) = \frac{C_{cg}}{\sum_{j=1}^G C_{cj}} \times 10{,}000$$

Followed by natural log plus one variance stabilization:
$$X_{cg} = \log\left(1 + \text{CP10k}(C_{cg})\right)$$

### C. Immediate Early Gene (IEG) & Covariate Residualization
Technical stress induced during cell dissociation and sorting triggers transcription of Immediate Early Genes (*FOS, FOSB, JUN, JUNB, JUND, EGR1, ATF3, IER2, ZFP36*). Control cells are residualized against technical covariates in closed form:

1. **Covariate Vector**:
   * $z$-scored mitochondrial percentage: $\mathbf{z}_{\text{mito}} \in \mathbb{R}^N$
   * $z$-scored expression of the core 12-IEG panel: $\mathbf{z}_{\text{IEG}} \in \mathbb{R}^N$
2. **Design Matrix**:
   $$D = \begin{bmatrix} \mathbf{z}_{\text{mito}} & \mathbf{z}_{\text{IEG}} & \mathbf{1} \end{bmatrix} \in \mathbb{R}^{N \times 3}$$
3. **Least-Squares Residualization**:
   $$B = (D^\top D)^{-1} D^\top X_{\text{ctrl}} \in \mathbb{R}^{3 \times G}$$
   $$X_{\text{resid}} = X_{\text{ctrl}} - D B$$
4. **Non-Negative Shift**:
   $$\text{shift}_g = \max\left(0, -\min_{c} X_{\text{resid}, cg}\right)$$
   $$X_{\text{clean}} = X_{\text{resid}} + \mathbf{shift}$$

### D. Highly Variable Gene (HVG) Selection
Selection of top **5,000 Highly Variable Genes (HVGs)**:
1. Mean expression binning across 20 expression intervals.
2. Dispersion calculation:
   $$d_g = \frac{\sigma_g^2}{\mu_g}$$
3. The top 5,000 genes with highest standardized dispersion are retained.

---

## 3. Component 2: The 6 Biological Knowledge Graphs

Six complementary biological knowledge bases provide structural prior geometry:

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                           6 Biological Knowledge Graphs                                 │
├──────────────────────────┬─────────────────────────────┬────────────────────────────────┤
│ 1. STRING v12            │ Physical & Functional PPI   │ Protein-protein binding edges  │
│ 2. MSigDB Hallmark       │ Canonical Pathways          │ 50 biological states/pathways  │
│ 3. CORUM 3.0             │ Protein Complexes           │ Mammalian multi-protein units  │
│ 4. Human Protein Atlas   │ Subcellular Localization    │ Spatial compartment colocation │
│ 5. Pfam / InterPro       │ Protein Domain Architecture │ Shared biochemical domains     │
│ 6. HGNC Gene Family      │ Evolutionary Families       │ Curated family trees & GO terms│
└──────────────────────────┴─────────────────────────────┴────────────────────────────────┘
```

### Detailed Breakdown of the 6 Priors

#### 1. STRING v12 (Physical & Functional Protein Interactions)
* **Biological Scope**: Physical binding, metabolic assemblies, and signaling interactions among human proteins.
* **Raw Data Source**: STRING v12 Homo sapiens network (`9606.protein.links.v12.0.txt`).
* **Transformation & Graph Build**:
  - Threshold: evidence score $w_{ij} \ge 400$.
  - Symmetric adjacency: $A_{ij} = w_{ij} / 1000.0$ with zero diagonal.
  - Normalized Laplacian: $L = I - D^{-1/2} A D^{-1/2}$.

#### 2. MSigDB Hallmark Gene Sets (Canonical Biological Pathways)
* **Biological Scope**: 50 curated gene sets representing coherent biological processes.
* **Raw Data Source**: MSigDB Hallmark Collection v2023.2 GMT.
* **Transformation & Graph Build**:
  - Binary bipartite incidence matrix: $B \in \{0, 1\}^{G \times 50}$.
  - Co-pathway adjacency: $A = B B^\top$ (zero diagonal).

#### 3. CORUM 3.0 (Mammalian Protein Complexes)
* **Biological Scope**: Curated mammalian multi-protein complexes.
* **Raw Data Source**: CORUM 3.0 Core Complex database.
* **Transformation & Graph Build**:
  - Subunit incidence matrix: $C \in \{0, 1\}^{G \times K_{\text{complex}}}$.
  - Pairwise Jaccard similarity adjacency:
    $$A_{ij} = \frac{|C_i \cap C_j|}{|C_i \cup C_j|}$$

#### 4. Human Protein Atlas / COMPARTMENTS (Subcellular Spatial Localization)
* **Biological Scope**: Subcellular spatial compartmentalization.
* **Raw Data Source**: Jensen COMPARTMENTS integrated with HPA confocal microscopy.
* **Transformation & Graph Build**:
  - Filter: localization evidence score $\ge 2.5$.
  - Spatial binary vectors: $\mathbf{s}_i \in \{0, 1\}^{C}$.
  - Inner-product adjacency: $A_{ij} = \mathbf{s}_i^\top \mathbf{s}_j$.

#### 5. Pfam / InterPro (Protein Domain Architecture)
* **Biological Scope**: Modular biochemical domain compositions.
* **Raw Data Source**: InterPro / Pfam domain coordinate annotations.
* **Transformation & Graph Build**:
  - Domain Jaccard similarity: $A_{ij} = \text{Jaccard}(\text{domains}_i, \text{domains}_j)$.

#### 6. HGNC Gene Family Hierarchy (Evolutionary & Functional Families)
* **Biological Scope**: Curated human gene family hierarchies and molecular functions.
* **Raw Data Source**: HGNC family trees and UniProtKB feature tables.
* **Transformation & Graph Build**:
  - IDF feature selection (filtering terms present in $>30\%$ of genes).
  - Co-membership graph and 2048-bucket disambiguation hashes.

---

### Multiplex Laplacian Heat Kernel Diffusion & Reduction
Each adjacency matrix $A_m \in \mathbb{R}^{G \times G}$ is converted to its normalized symmetric Laplacian:
$$L_m = I - D_m^{-1/2} A_m D_m^{-1/2}$$

Laplacian Matrix Exponential (Heat Kernel) at diffusion time $\beta = 0.2$:
$$S_m = \exp(-\beta L_m)$$

The 6 diffused representations are stacked and reduced via SVD to generate the 64D biological prior:
$$\mathbf{f}_{\text{family64}} = \text{SVD}_{64}\left( [S_1 \mid S_2 \mid \dots \mid S_6] \right)$$

---

## 4. Component 3: Control Program Factorization

### Mathematical Formulation
Consensus Non-Negative Matrix Factorization (cNMF) decomposes cleaned control cells $X_{\text{ctrl}} \in \mathbb{R}_{+}^{N_{\text{ctrl}} \times G}$ into $K=64$ non-negative gene programs:
$$X_{\text{ctrl}} \approx W_{\text{ctrl}} H_{\text{ctrl}}$$
where:
* $H_{\text{ctrl}} \in \mathbb{R}_{+}^{64 \times G}$: 64 invariant control gene programs.
* $W_{\text{ctrl}} \in \mathbb{R}_{+}^{N_{\text{ctrl}} \times 64}$: Per-cell program usage weights.

---

## 5. Component 4: Continuous Response Program SVD Projection

### Mathematical Formulation
Per-condition perturbation response residuals relative to matched control:
$$\Delta X_p = X_p - \hat{X}_{\text{ctrl}}(p)$$

Projection onto $K=210$ response program bases:
$$\Delta X_p \approx C_p R_{210}$$
where $C_p \in \mathbb{R}^{210}$ and $R_{210} \in \mathbb{R}^{210 \times G}$.

The 64D SVD projection basis $V_{\text{top64}} \in \mathbb{R}^{210 \times 64}$:
$$V_{\text{top64}} = \text{SVD}_{64}(C)$$
$$\mathbf{s}_p = C_p V_{\text{top64}} \in \mathbb{R}^{64}$$

### Implementation Snippet
```python
def _fit_svd_basis(
    targets: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit 64D SVD basis from response coefficients."""
    c_fit = np.asarray(targets["control_coefficients_fit"], dtype=np.float32)
    c_tune = np.asarray(targets["control_coefficients_tune"], dtype=np.float32)
    c_train = np.concatenate([c_fit, c_tune], axis=0)

    # Singular Value Decomposition of response manifold
    _, _, vh = np.linalg.svd(c_train, full_matrices=False)
    v_top64 = vh[:64].T.astype(np.float32)

    proj_fit = c_fit @ v_top64
    proj_tune = c_tune @ v_top64
    return proj_fit, proj_tune, v_top64
```

---

## 6. Component 5: Control Centroid Distribution MLP

### Mathematical Formulation
Pre-perturbation cellular heterogeneity is parameterized as a Gaussian Mixture Model over 64 archetypes:
$$p(\text{cell } c \in \text{Cluster } k \mid x_c) = \pi_k \cdot \mathcal{N}(x_c \mid \boldsymbol{\mu}_k, \Sigma_k)$$
The `DistributionMLP` maps perturbation identity $\mathbf{g}_p$ to expected mixture weights:
$$\mathbf{p}_p = \text{Softmax}\left(\text{MLP}(\mathbf{g}_p)\right) \in \Delta^{63}$$
In Hopfield query space, the inner product $\mathbf{p}_i^\top \mathbf{p}_j$ computes expected co-clustering probability.

### Implementation Snippet (`src/rico/domain/ctrl19_holdout.py`)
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

## 7. Component 6: 192D Query Descriptor Assembly

### Mathematical Formulation
The final query descriptor $Q \in \mathbb{R}^{N \times 192}$ is formed by concatenating the 3 standardized blocks with sub-space metric scaling:
$$Q = \left[ \alpha \cdot \text{Std}(\mathbf{p}_{\text{cluster64}}) \;\middle\|\; \beta \cdot \text{Std}(\mathbf{z}_{\text{svd64}}) \;\middle\|\; \gamma \cdot \text{Std}(\mathbf{f}_{\text{family64}}) \right]$$

```
┌──────────────────────────────┬──────────────────────────────┬──────────────────────────────┐
│ Block 1: 64D Cluster Prob    │ Block 2: 64D Linear SVD      │ Block 3: 64D Family Prior    │
├──────────────────────────────┼──────────────────────────────┼──────────────────────────────┤
│ Soft Cluster Posteriors      │ Response Program SVD Basis   │ 6-Layer Multiplex Diffusion  │
│ (Non-linear Mixture Archetype)│ (Continuous Linear Tail)    │ (Biological Gene Network)    │
└──────────────────────────────┴──────────────────────────────┴──────────────────────────────┘
```

### Implementation Snippet
```python
def build_cluster64_descriptors(
    *,
    response_targets_path: Path,
    ctrl19_holdout_path: Path,
    family64_path: Path,
    method: Literal["linear_ridge", "knn_retrieval"] = "knn_retrieval",
    retrieval_pool: Literal["fit_only", "fit_and_tune"] = "fit_only",
    knn_k: int = 16,
    knn_temperature: float = 0.18,
    cluster64_scale: float = 1.5,
    svd64_scale: float = 0.4,
    family64_scale: float = 1.4,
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

    # 2. 64D SVD Response Basis & KNN holdout estimation
    proj_fit, proj_tune, v_top64 = _fit_svd_basis(targets)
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

## 8. Component 7: Modern Continuous Hopfield Memory & Compound Inference

### Neural Architecture Diagram
```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        HOPFIELD METRIC LEARNING ARCHITECTURE                           │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│  Query Descriptor (192D)                          Training Key Descriptors (122 × 192) │
│  [α·Cluster64  β·SVD64  γ·Family64]              [α·Cluster64  β·SVD64  γ·Family64]    │
│            │                                                    │                      │
│            ▼                                                    ▼                      │
│  ┌─────────────────────────┐                           ┌─────────────────────────┐     │
│  │ Linear(192 → 384) + SiLU│                           │ Linear(192 → 384) + SiLU│     │
│  │ LayerNorm(384)          │                           │ LayerNorm(384)          │     │
│  │ Linear(384 → 384) + SiLU│                           │ Linear(384 → 384) + SiLU│     │
│  │ Linear(384 → 128)       │                           │ Linear(384 → 128)       │     │
│  │ L2 Normalization        │                           │ L2 Normalization        │     │
│  └─────────────────────────┘                           └─────────────────────────┘     │
│            │ (1 × 128)                                          │ (122 × 128)          │
│            └─────────────────────────┬──────────────────────────┘                      │
│                                      ▼                                                 │
│                     Scaled Cosine Similarity Logits                                    │
│                        S_ij = (q_i · k_j) / τ(q_i)                                     │
│                                      │                                                 │
│                                      ▼                                                 │
│                     Adaptive Softmax Attention Weights                                 │
│                     w_i = Softmax( S_i / τ(q_i) )  ∈ Δ^{N-1}                           │
│                                      │                                                 │
│                                      ▼                                                 │
│                     Associative Memory Value Readout                                   │
│                     Δŷ_hop(i) = ∑_j w_ij · Δy_j  (1 × 5,000)                           │
│                                      │                                                 │
│                                      ▼                                                 │
│                     Confidence-Gated Prior & Residual Fusion                           │
│                     Δŷ_fused(i) = (1 - g(i)) Δŷ_hop + g(i) Δŷ_prior + w_res · r̂_i     │
│                                      │                                                 │
│                                      ▼                                                 │
│                     Empirical Bayes SNR Variance Calibration                           │
│                     ŷ_i = (x̄_ctrl + Δŷ_fused(i)) ⊙ w_SNR                              │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Complete Mathematical Formulation

Given memory bank $M \in \mathbb{R}^{N_{\text{mem}} \times G}$ containing observed delta responses ($\Delta y \in \mathbb{R}^{5000}$), queries $Q \in \mathbb{R}^{N_{\text{test}} \times 192}$ and keys $K \in \mathbb{R}^{N_{\text{mem}} \times 192}$:

#### 1. Non-Linear Metric Encoder
$$E(\mathbf{x}) = \text{L2Normalize}\left(\text{Linear}_{128}\left(\text{SiLU}\left(\text{Linear}_{384}\left(\text{LayerNorm}\left(\text{SiLU}\left(\text{Linear}_{384}(\mathbf{x})\right)\right)\right)\right)\right)\right)$$

#### 2. Sigmoidal Adaptive Uncertainty Temperature Scaling
$$\tau(p) = \tau_{\min} + (\tau_{\max} - \tau_{\min}) \cdot \sigma\left(\kappa \cdot (\theta_{\tau} - \text{sim}_{\max}(p))\right)$$
where $\tau_{\min} = 0.052, \tau_{\max} = 0.30, \theta_{\tau} = 0.70, \kappa = 25.0$.

#### 3. Dual-Space Latent Response Basis Projection
$$\hat{\mathbf{y}}_{\text{basis}}(p) = \mathbf{c}_{\text{pred}}(p) \mathbf{R}_{210}^\top + \mathbf{s}_{\text{shift}}(p)$$
$$\mu(p) = \mu_{\text{base}} + \mu_{\text{ood}} \cdot \sigma\left(1.0 \cdot (\theta_{\text{dual}} - \text{sim}_{\max}(p))\right)$$
$$\hat{\mathbf{y}}_{\text{dual}}(p) = (1 - \mu(p)) \hat{\mathbf{y}}_{\text{Hopfield}}(p) + \mu(p) \hat{\mathbf{y}}_{\text{basis}}(p)$$
where $\mu_{\text{base}} = 0.25, \mu_{\text{ood}} = 0.40, \theta_{\text{dual}} = 0.50$, and $\mathbf{R}_{210} \in \mathbb{R}^{5000 \times 210}$ is the orthogonal response basis.

#### 4. Confidence-Gated Graph Diffusion Subspace Prior
$$\mathbf{W}_{\text{prior}} = \left(\mathbf{X}_{\text{diff}}^\top \mathbf{X}_{\text{diff}} + \lambda_{\text{prior}} \mathbf{I}\right)^{-1} \mathbf{X}_{\text{diff}}^\top \mathbf{Y}_{\text{fit}}$$
$$\hat{\mathbf{y}}_{\text{prior}}(p) = \mathbf{x}_{\text{diff}}(p) \mathbf{W}_{\text{prior}} + \mathbf{s}_{\text{shift}}(p)$$
$$g(p) = w_{\text{prior}} \cdot \sigma\left(\beta \cdot (\theta_{\text{prior}} - \text{sim}_{\max}(p))\right)$$
where $\lambda_{\text{prior}} = 50.0, w_{\text{prior}} = 0.30, \theta_{\text{prior}} = 0.45, \beta = 1.0$.

#### 5. 192D Fit Residual Ridge Correction
$$\mathbf{R}_{\text{fit}} = \mathbf{Y}_{\text{fit}} - \hat{\mathbf{Y}}_{\text{hop\_fit}}$$
$$\mathbf{W}_{\text{res}} = \left(\mathbf{X}_{192}^\top \mathbf{X}_{192} + \lambda_{\text{res}} \mathbf{I}\right)^{-1} \mathbf{X}_{192}^\top \mathbf{R}_{\text{fit}}$$
$$\hat{\mathbf{r}}_p = \mathbf{x}_{192}(p) \mathbf{W}_{\text{res}}$$
where $\lambda_{\text{res}} = 15{,}000.0, w_{\text{res}} = 0.15$.

#### 6. Empirical Bayes Target Gene SNR Variance Calibration
$$\mathbf{w}_{\text{SNR}} = \left(\frac{\boldsymbol{\sigma}^2}{\boldsymbol{\sigma}^2 + \alpha \cdot \sigma_{\text{med}}^2}\right)^\gamma$$
where $\boldsymbol{\sigma}^2$ is the empirical variance vector across the 5,000 target genes, $\alpha = 0.35$, and $\gamma = 0.40$.

#### 7. Final Closed-Form Compound Prediction
$$\hat{\mathbf{y}}_p = \left( (1 - g(p)) \hat{\mathbf{y}}_{\text{dual}}(p) + g(p) \hat{\mathbf{y}}_{\text{prior}}(p) + w_{\text{res}} \hat{\mathbf{r}}_p \right) \odot \mathbf{w}_{\text{SNR}}$$

---

### Dual Canonical Loss Functions & Training Objective

Training optimizes the metric encoder $E_\theta$ through two complementary information-theoretic objectives:

#### 1. Primary Metric Alignment KL Divergence ($\mathcal{L}_{\text{KL}}$)
Aligns the predicted perturbation query similarity logits with the empirical response manifold similarity matrix $\mathbf{T}_{\text{resp}}$:
$$\mathcal{L}_{\text{KL}} = D_{\text{KL}}\left( \text{Softmax}\left(\frac{E_\theta(\mathbf{X}) E_\theta(\mathbf{X})^\top}{\tau_{\text{sim}}}\right) \;\Bigg\|\; \mathbf{T}_{\text{resp}} \right)$$
where $\mathbf{T}_{\text{resp}} = \text{Softmax}\left(\frac{\mathbf{C} \mathbf{C}^\top}{\tau_{\text{target}}}\right)$ is the response coefficient similarity matrix with zeroed diagonal.

#### 2. Denoised Coefficient-Bank Posterior Regularization ($\mathcal{L}_{\text{bank}}$)
Enforces structural manifold coherence by requiring the retrieved coefficient mixture $\tilde{\mathbf{C}}_{\text{pred}} = \mathbf{A} \mathbf{C}_{\text{fit}}$ to accurately reconstruct the target coefficient bank posterior:
$$\mathcal{L}_{\text{bank}} = D_{\text{KL}}\left( \text{Softmax}\left(\frac{\text{CenteredL2}(\tilde{\mathbf{C}}_{\text{pred}}) \mathbf{C}_{\text{bank}}^\top}{\tau_{\text{bank}}}\right) \;\Bigg\|\; \mathbf{T}_{\text{bank}} \right)$$

#### Joint Training Objective
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{KL}} + \lambda_{\text{bank}} \cdot \mathcal{L}_{\text{bank}}$$
* Hyperparameters: $\lambda_{\text{bank}} = 0.8$, $\tau_{\text{sim}} = 0.041$, $\tau_{\text{target}} = 0.043$, $\tau_{\text{bank}} = 0.03$, AdamW optimizer ($\text{lr} = 2\times 10^{-4}$, $\text{weight\_decay} = 1\times 10^{-3}$, gradient clip norm $\le 5.0$).

---

### Benchmark Evaluation Objective

The competition and validation benchmark evaluates mean Pearson correlation of predicted transcriptomic shifts on unseen holdout perturbations across the top 5,000 highly variable genes:
$$\text{Pearson }\Delta = \frac{1}{N_{\text{hold}}} \sum_{p=1}^{N_{\text{hold}}} \frac{\sum_{g=1}^{5000} (\hat{\Delta}_{pg} - \bar{\hat{\Delta}}_p)(\Delta_{pg} - \bar{\Delta}_p)}{\sqrt{\sum_{g=1}^{5000} (\hat{\Delta}_{pg} - \bar{\hat{\Delta}}_p)^2} \sqrt{\sum_{g=1}^{5000} (\Delta_{pg} - \bar{\Delta}_p)^2}}$$

---

## 9. Summary of Progression & Leaderboard

| Iteration / Milestone | Architecture Details | Holdout Pearson $\Delta$ | Gain vs Base | Status |
| :--- | :--- | :---: | :---: | :---: |
| **1. Original Baseline** | 147D (19D continuous ctrl19 + 64D SVD + single family prior) | $0.536000$ | — | Initial |
| **2. Multi-Tower Multiplex** | 147D (19D ctrl19 + 64D SVD + 7-prior Laplacian Diffusion) | $0.559902$ | $+0.023902$ | Stepped |
| **3. 192D Cluster-Prob v1** | 192D Simplex ($\alpha=1.0, \beta=1.0, \gamma=1.0$) | $0.565872$ | $+0.029872$ | Stepped |
| **4. Cluster64 v2** | Moderate Scaling ($\alpha=1.3, \beta=0.8, \gamma=1.3$) | $0.566619$ | $+0.030619$ | Stepped |
| **5. Cluster64 v3** | SVD Tail Downscaling ($\beta=0.4$) | $0.569217$ | $+0.033217$ | Stepped |
| **6. Canonical SOTA Baseline** | 6-Prior Multiplex + $\alpha=1.5, \beta=0.4, \gamma=1.4$ | $0.571197$ | $+0.035197$ | Baseline |
| **7. SOTA v5** | Sigmoidal Adaptive Uncertainty ($\tau=0.052 \to 0.30$) + Prior Gate | $0.573307$ | $+0.037307$ | Stepped |
| **8. Canonical SOTA v6** | **Dual-Space Basis Projection + Residual Ridge + SNR Shrinkage** | **`0.575361`** | **`+0.039361` (+41.6 bps)** | **[FROZEN CANONICAL]** |
| **9. Multi-Scale Peak (Ref)** | Multi-Scale Spectral Diffusion ($\beta \in \{0.05, 0.20, 1.00\}$) | $0.575459$ | $+0.039459$ (+42.6 bps) | Theoretical Bound |

*Verified Pipeline Lineage: Run `01M2ZFP03ZKSRJ8T41NHHHGX04` (Pearson Delta = 0.575361, Q4 = 0.7890).*
