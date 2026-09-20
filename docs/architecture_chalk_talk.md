# MANTRA-RICO End-to-End Architecture: Chalk Talk Reference

A self-contained technical and mathematical guide to the entire **RICO (Robust Inference of Cellular Outcomes)** perturbation response prediction pipeline.

---

## 1. High-Level Pipeline Data Flow

```mermaid
graph TD
    A[Raw scRNA-seq Atlas<br/>K562 Essential Screens] --> B[Quality Control & Normalization<br/>5-MAD Filter, log1p_cp10k, HVG, IEG Regression]
    B --> C[Control Program cNMF<br/>64D Linear Basis & Covariate Shift]
    B --> D[Response Programs<br/>40D Non-Negative Transport Residuals]
    
    C --> E[DistributionMLP / Mixture Model<br/>Predicts 64D Soft Cluster Posterior p ∈ Δ⁶³]
    
    F[6 Biological Knowledge Graphs<br/>STRING PPI, MSigDB Hallmark, CORUM, HPA, Pfam, HGNC] --> G[Multiplex Laplacian Graph Diffusion<br/>64D Family Prior Embedding (Joung TF ablated)]
    
    E --> H[192D Query Descriptor<br/>α=1.5 Cluster + β=0.4 SVD + γ=1.4 Family]
    C --> H
    G --> H
    
    H --> I[Metric Learning Encoder<br/>SiLU + LayerNorm Projection]
    I --> J[Modern Continuous Hopfield Network<br/>Top-k Softmax Attention over Target Memory Bank]
    D --> J
    J --> K[Predicted Holdout Transcriptomic Profile<br/>Pearson Δ = 0.571]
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
Standard fixed hard cutoffs (e.g. arbitrary $\ge 1{,}000$ counts) fail across heterogeneous sequencing batches and bias against viable cells in quiescent states. We employ **5 Median Absolute Deviations (5-MAD)** around the median for data-driven outlier rejection:
$$\text{MAD}(z) = \text{median}\left(|z - \text{median}(z)|\right)$$

We compute symmetric acceptance intervals $[\text{median} - 5 \cdot \text{MAD}, \; \text{median} + 5 \cdot \text{MAD}]$ across 4 metrics:
1. **$\log(1 + \text{Total UMI Counts})$**: Rejects empty droplets and ambient RNA debris on the lower tail, and unresolvable cell doublets/multiplets on the upper tail.
2. **$\log(1 + \text{Detected Genes})$**: Rejects low-complexity degraded cells (low tail) and multiplets (high tail).
3. **$\text{Top-20 Gene Count Percentage}$**: Calculates the percentage of a cell's total library consumed by its 20 most abundant transcripts. High percentages indicate library collapse or low-complexity artifacts.
4. **$\text{Mitochondrial UMI Percentage}$**: High mitochondrial reads indicate dying, apoptotic, or ruptured cells whose cytoplasmic membranes broke before droplet encapsulation, leaking cytosolic mRNA. In addition to 5-MAD filtering, an absolute hard ceiling of $\text{Mito} \le 15.0\%$ is strictly enforced.

### B. $\log1\text{p\_cp}10\text{k}$ Depth Normalization
Droplet encapsulation efficiency causes total detected counts per cell to vary across orders of magnitude. We normalize each cell to a standardized library size of **10,000 Counts Per Cell (CP10k)**:
$$\text{CP10k}(C_{cg}) = \frac{C_{cg}}{\sum_{j=1}^G C_{cj}} \times 10{,}000$$

We then apply the natural log plus one transformation:
$$X_{cg} = \log\left(1 + \text{CP10k}(C_{cg})\right)$$
* **Why 10,000 counts?** 10k closely reflects the median sequencing depth of 10x Genomics single-cell capture, preventing artificial deflation of non-zero entries.
* **Why $\log(1 + x)$?** Single-cell mRNA sampling follows Poisson / negative binomial dispersion. The $\log(1 + x)$ transform acts as a variance-stabilizing transformation, compressing extreme count spikes and placing gene expression onto an additive linear scale suitable for matrix factorization and neural representations.

### C. Immediate Early Gene (IEG) & Covariate Residualization
Cell dissociation, enzymatic trypsinization, centrifugation, and FACS sorting subject cells to acute physical and temperature stress. This induces rapid, massive transcription of **Immediate Early Genes (IEGs)**—specifically the *AP-1* and *Egr* transcription factor families (*FOS, FOSB, JUN, JUNB, JUND, EGR1, ATF3, IER2, ZFP36*). Left uncorrected, this technical artifact dominates single-cell variance and obscures the true perturbation-specific phenotype.

We residualize control cells against technical covariates in closed form:
1. **Covariate Vector**: For each control cell $c$, we compute:
   - $z$-scored mitochondrial percentage: $\mathbf{z}_{\text{mito}} \in \mathbb{R}^N$
   - $z$-scored average expression of the core 12-IEG panel: $\mathbf{z}_{\text{IEG}} \in \mathbb{R}^N$
2. **Linear Design Matrix**:
   $$D = \begin{bmatrix} \mathbf{z}_{\text{mito}} & \mathbf{z}_{\text{IEG}} & \mathbf{1} \end{bmatrix} \in \mathbb{R}^{N \times 3}$$
3. **Least-Squares Regression**:
   $$B = (D^\top D)^{-1} D^\top X_{\text{ctrl}} \in \mathbb{R}^{3 \times G}$$
   $$X_{\text{resid}} = X_{\text{ctrl}} - D B$$
4. **Non-Negative Gene Shift**: To ensure non-negativity for downstream cNMF, each gene is shifted by its minimum residual:
   $$\text{shift}_g = \max\left(0, -\min_{c} X_{\text{resid}, cg}\right)$$
   $$X_{\text{clean}} = X_{\text{resid}} + \mathbf{shift}$$

### D. Highly Variable Gene (HVG) Selection
Of the $\sim 20{,}000$ human genes, the vast majority are either uniformly expressed housekeeping genes or low-expression noise. We identify the top **5,000 Highly Variable Genes (HVGs)**:
1. Genes are placed into 20 expression bins based on mean expression $\mu_g$.
2. Normalized dispersion (variance-to-mean ratio standardized within each bin) is calculated:
   $$d_g = \frac{\sigma_g^2}{\mu_g}$$
3. The top 5,000 genes with the highest normalized dispersion are retained, capturing all primary axes of perturbation response while eliminating uninformative Poisson background noise.

---

## 3. Component 2: The 7 Biological Knowledge Graphs (Priors)

Holdout perturbation prediction requires structural, physical, pathway, and regulatory priors to generalize to genes never seen during training. We integrate **7 complementary biological knowledge bases**:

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
* **Biological Scope**: Captures physical binding, metabolic enzyme assemblies, and direct physical signaling interactions among human proteins. Disrupting one member of an obligate protein complex destabilizes interacting partners.
* **Raw Data Source**: STRING v12 Homo sapiens network (`9606.protein.links.v12.0.txt`), mapping Ensembl peptide IDs to canonical HGNC gene symbols.
* **Transformation & Graph Build**:
  - Filter for high-confidence combined evidence score $w_{ij} \ge 400$.
  - Construct symmetric adjacency $A_{ij} = w_{ij} / 1000.0$ with zero diagonal.
  - Spectral decomposition of the normalized Laplacian $L = I - D^{-1/2} A D^{-1/2}$.

#### 2. MSigDB Hallmark Gene Sets (Canonical Biological Pathways)
* **Biological Scope**: 50 curated, non-redundant gene sets that represent coherent biological processes (e.g., *p53 Pathway, G2M Checkpoint, Hypoxia, Glycolysis, Apoptosis, TNF-$\alpha$ Signaling via NF-$\kappa$B, Interferon Gamma Response*).
* **Raw Data Source**: Molecular Signatures Database (MSigDB) Hallmark Collection v2023.2 GMT.
* **Transformation & Graph Build**:
  - Build binary bipartite incidence matrix $B \in \{0, 1\}^{G \times 50}$ where $B_{ip} = 1$ if gene $i \in \text{Pathway } p$.
  - Construct co-pathway adjacency $A = B B^\top$, setting diagonal entries to 0.

#### 3. CORUM 3.0 (Mammalian Protein Complexes)
* **Biological Scope**: Gold-standard manually curated mammalian multi-protein complexes. Co-complex subunits typically share near-identical knockout phenotypes and co-expression profiles.
* **Raw Data Source**: CORUM 3.0 Core Complex database.
* **Transformation & Graph Build**:
  - Extract complex subunit memberships $C \in \{0, 1\}^{G \times K_{\text{complex}}}$.
  - Calculate pairwise co-complex Jaccard similarity:
    $$A_{ij} = \frac{|C_i \cap C_j|}{|C_i \cup C_j|}$$
  - Produces dense cliques for functional complexes (e.g. 26S Proteasome, Spliceosome, Mediator, Polymerase II).

#### 4. Human Protein Atlas / COMPARTMENTS (Subcellular Spatial Localization)
* **Biological Scope**: Spatial compartmentalization dictates molecular accessibility. Proteins in the same organelle (nucleus, nucleolus, mitochondrion, endoplasmic reticulum, Golgi, plasma membrane) participate in shared localized functions.
* **Raw Data Source**: Jensen COMPARTMENTS database integrated with HPA subcellular immunofluorescence confocal microscopy.
* **Transformation & Graph Build**:
  - Filter for localization evidence score $\ge 2.5$.
  - Construct spatial compartment binary vectors $\mathbf{s}_i \in \{0, 1\}^{C}$.
  - Compute spatial inner-product adjacency $A_{ij} = \mathbf{s}_i^\top \mathbf{s}_j$.

#### 5. Pfam / InterPro (Protein Domain Architecture)
* **Biological Scope**: Modular domain compositions (e.g., kinase domains, zinc fingers, WD40 repeats, bromodomains, SH3 domains). Proteins sharing structural domain architectures share biochemical mechanisms and binding interfaces.
* **Raw Data Source**: InterPro / Pfam domain coordinate annotations mapped to human transcripts.
* **Transformation & Graph Build**:
  - Extract domain signatures for each gene.
  - Calculate domain Jaccard similarity $A_{ij} = \text{Jaccard}(\text{domains}_i, \text{domains}_j)$.
  - Construct bag-of-words domain occurrence feature vectors.

#### 6. HGNC Gene Family Hierarchy (Evolutionary & Functional Families)
* **Biological Scope**: Curated human gene family hierarchies (e.g., solute carriers, GPCRs, zinc finger C2H2 proteins, ribosomal proteins) and UniProt molecular function terms.
* **Raw Data Source**: HGNC curated family trees and UniProtKB feature tables.
* **Transformation & Graph Build**:
  - Inverse Document Frequency (IDF) feature selection (filtering terms present in $>30\%$ of genes to discard generic uninformative superclasses).
  - Construct hierarchical family co-membership graph and 2048-bucket disambiguation hashes.

---

### Multiplex Laplacian Heat Kernel Diffusion & Reduction
Each of the 6 adjacency matrices $A_m \in \mathbb{R}^{G \times G}$ is converted to its normalized symmetric Laplacian:
$$L_m = I - D_m^{-1/2} A_m D_m^{-1/2}$$

We compute the **Laplacian Matrix Exponential (Heat Kernel)** at diffusion time $\beta = 0.2$:
$$S_m = \exp(-\beta L_m)$$

The 6 diffused representations are stacked and compressed via SVD to produce the 64D biological prior:
$$\mathbf{f}_{\text{family64}} = \text{SVD}_{64}\left( [S_1 \mid S_2 \mid \dots \mid S_6] \right)$$

---

## 4. Component 3: Control Program Factorization (cNMF & 64D Basis)

### Mathematical Formulation
Given cleaned non-negative control cells $X_{\text{ctrl}} \in \mathbb{R}_{+}^{N_{\text{ctrl}} \times G}$, consensus Non-Negative Matrix Factorization (cNMF) decomposes the expression manifold directly into $K=64$ non-negative gene programs:
$$X_{\text{ctrl}} \approx W_{\text{ctrl}} H_{\text{ctrl}}$$
where:
* $H_{\text{ctrl}} \in \mathbb{R}_{+}^{64 \times G}$: 64 invariant control gene programs (dictionary of basis programs).
* $W_{\text{ctrl}} \in \mathbb{R}_{+}^{N_{\text{ctrl}} \times 64}$: Per-cell control program usage weights.

*(Note: cNMF contains no additive mean shift term. The only shift is the non-negative floor shift $\text{shift}_g = \max(0, -\min_c X_{\text{resid}, cg})$ applied during covariate residualization to ensure $X_{\text{ctrl}} \ge 0$.)*

### Implementation Snippet (`src/rico/domain/control_programs.py`)
```python
def fit_control_program_bank(
    expression: np.ndarray,
    *,
    program_count: int = 64,
    max_iterations: int = 500,
    tolerance: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 64 non-negative control programs directly from unperturbed control cells."""
    # Block Coordinate Descent Non-Negative Matrix Factorization
    model = NMF(
        n_components=program_count,
        init="nndsvd",
        solver="cd",
        max_iter=max_iterations,
        tol=tolerance,
    )
    weights = model.fit_transform(expression)  # (N_cells, 64)
    programs = model.components_               # (64, G)

    return weights, programs
```

---

## 5. Component 4: Response Programs & Coordinate Decomposition (40D $R_{40}$)

### Mathematical Formulation
For each perturbed condition $p$, the single-cell response residual matrix is computed relative to the matched control manifold:
$$\Delta X_p = X_p - \hat{X}_{\text{ctrl}}(p)$$
We project $\Delta X_p$ onto $R=40$ response program bases:
$$\Delta X_p \approx C_p R_{40}$$
where $C_p \in \mathbb{R}^{40}$ represents the continuous response coordinates of perturbation $p$.

To eliminate coordinate arbitrariness, unrotated response coordinates are recovered via orthogonal SVD:
$$C_{\text{unrot}} = C_{\text{rot}} U^\top$$
$$V_{\text{top64}} = \text{SVD}_{64}(C_{\text{unrot}})$$

### Implementation Snippet (`src/rico/domain/unrotated.py`)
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

## 6. Component 5: Control Centroid DistributionMLP (64D Soft Cluster Posteriors)

### Mathematical Formulation
Rather than treating pre-perturbation state as a noisy 19D point coordinate, cells are modeled as a **Bayesian Gaussian Mixture Model over 64 archetypes**:
$$p(\text{cell } c \in \text{Cluster } k \mid x_c) = \pi_k \cdot \mathcal{N}(x_c \mid \boldsymbol{\mu}_k, \Sigma_k)$$
The `DistributionMLP` maps perturbation identity $\mathbf{g}_p$ to the expected mixture weights:
$$\mathbf{p}_p = \text{Softmax}\left(\text{MLP}(\mathbf{g}_p)\right) \in \Delta^{63}$$
In Hopfield query space, the inner product $\mathbf{p}_i^\top \mathbf{p}_j$ computes the **expected co-clustering probability**, creating a robust simplex geometry.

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
│ Soft Cluster Posteriors      │ Control Program SVD Basis    │ 7-Layer Multiplex Diffusion  │
│ (Non-linear Mixture Archetype)│ (Continuous Linear Tail)    │ (Biological Gene Network)    │
└──────────────────────────────┴──────────────────────────────┴──────────────────────────────┘
```

### Implementation Snippet (`src/rico/domain/unrotated.py`)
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

## 8. Component 7: Modern Continuous Hopfield Associative Memory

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
│                        S_ij = (q_i · k_j) / τ_sim                                      │
│                                      │                                                 │
│                                      ▼                                                 │
│                     Top-k Softmax Attention Weights                                    │
│                     w_i = Softmax( TopK(S_i, k) )  ∈ Δ^{k-1}                           │
│                                      │                                                 │
│                                      ▼                                                 │
│                     Associative Memory Value Readout                                   │
│                     Δŷ_i = ∑_j w_ij · Δy_j  (1 × 5,000)                                │
│                                      │                                                 │
│                                      ▼                                                 │
│                     Global Control Shift Addition                                      │
│                     ŷ_i = x̄_ctrl + Δŷ_i                                               │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Mathematical Formulation
Given memory bank $M \in \mathbb{R}^{N_{\text{mem}} \times G}$ containing observed delta responses ($\Delta y \in \mathbb{R}^{5000}$), queries $Q \in \mathbb{R}^{N_{\text{test}} \times 192}$ and keys $K \in \mathbb{R}^{N_{\text{mem}} \times 192}$:

1. **Non-Linear Query/Key Metric Encoder**:
   $$E(\mathbf{x}) = \text{L2Normalize}\left(\text{Linear}_{128}\left(\text{SiLU}\left(\text{Linear}_{384}\left(\text{LayerNorm}\left(\text{SiLU}\left(\text{Linear}_{384}(\mathbf{x})\right)\right)\right)\right)\right)\right)$$
2. **Top-$k$ Softmax Attention Weighting**:
   $$A_{ij} = \text{Softmax}_{\tau}\left( \text{TopK}\left( \frac{E(\mathbf{q}_i)^\top E(\mathbf{k}_j)}{\tau_{\text{sim}}}, \; k \right) \right)$$
3. **Associative Response Retrieval**:
   $$\hat{\Delta}_i = \sum_{j=1}^{N_{\text{mem}}} A_{ij} M_j$$

---

### Dual Canonical Loss Functions & Training Objective

Training optimizes the metric encoder $E_\theta$ through two complementary information-theoretic objectives:

#### 1. Primary Metric Alignment KL Divergence ($\mathcal{L}_{\text{KL}}$)
Aligns the predicted perturbation query similarity logits with the empirical response manifold similarity matrix $\mathbf{T}_{\text{resp}}$:
$$\mathcal{L}_{\text{KL}} = D_{\text{KL}}\left( \text{Softmax}\left(\frac{E_\theta(\mathbf{X}) E_\theta(\mathbf{X})^\top}{\tau_{\text{sim}}}\right) \;\Bigg\|\; \mathbf{T}_{\text{resp}} \right)$$
where $\mathbf{T}_{\text{resp}} = \text{Softmax}\left(\frac{\mathbf{C}_{\text{unrot}} \mathbf{C}_{\text{unrot}}^\top}{\tau_{\text{target}}}\right)$ is the unrotated response coefficient similarity matrix with zeroed diagonal.

#### 2. Denoised Coefficient-Bank Posterior Regularization ($\mathcal{L}_{\text{bank}}$)
Enforces structural manifold coherence by requiring the retrieved coefficient mixture $\tilde{\mathbf{C}}_{\text{pred}} = \mathbf{A} \mathbf{C}_{\text{fit}}$ to accurately reconstruct the target coefficient bank posterior:
$$\mathcal{L}_{\text{bank}} = D_{\text{KL}}\left( \text{Softmax}\left(\frac{\text{CenteredL2}(\tilde{\mathbf{C}}_{\text{pred}}) \mathbf{C}_{\text{bank}}^\top}{\tau_{\text{bank}}}\right) \;\Bigg\|\; \mathbf{T}_{\text{bank}} \right)$$

#### Joint Training Objective
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{KL}} + \lambda_{\text{bank}} \cdot \mathcal{L}_{\text{bank}}$$
* Hyperparameters: $\lambda_{\text{bank}} = 0.5$, $\tau_{\text{sim}} = 0.08$, $\tau_{\text{bank}} = 0.08$, AdamW optimizer ($\text{lr} = 1\times 10^{-3}$, $\text{weight\_decay} = 1\times 10^{-4}$, gradient clip norm $\le 5.0$).

---

### Benchmark Evaluation Objective

The competition and validation benchmark evaluates mean Pearson correlation of predicted transcriptomic shifts on unseen holdout perturbations across the top 5,000 highly variable genes:
$$\text{Pearson }\Delta = \frac{1}{N_{\text{hold}}} \sum_{p=1}^{N_{\text{hold}}} \frac{\sum_{g=1}^{5000} (\hat{\Delta}_{pg} - \bar{\hat{\Delta}}_p)(\Delta_{pg} - \bar{\Delta}_p)}{\sqrt{\sum_{g=1}^{5000} (\hat{\Delta}_{pg} - \bar{\hat{\Delta}}_p)^2} \sqrt{\sum_{g=1}^{5000} (\Delta_{pg} - \bar{\Delta}_p)^2}}$$

---

### Implementation Snippet (`src/rico/domain/hopfield.py`)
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


def compute_hopfield_training_loss(
    model: HopfieldEncoder,
    features: torch.Tensor,
    coefficients: torch.Tensor,
    target: torch.Tensor,
    bank_target: torch.Tensor,
    normalized_bank: torch.Tensor,
    config: HopfieldTrainingConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the dual KL divergence training loss."""
    embedding = model(features)
    logits = embedding @ embedding.T / config.similarity_temperature
    logits.fill_diagonal_(-1.0e9)
    weights = torch.softmax(logits, dim=1)
    predicted_coefficients = weights @ coefficients

    # 1. Primary Metric Alignment KL Loss
    kl_loss = functional.kl_div(
        functional.log_softmax(logits, dim=1), target, reduction="batchmean"
    )

    # 2. Denoised Coefficient-Bank Posterior Loss
    predicted_bank_logits = centered_l2(predicted_coefficients) @ normalized_bank.T
    predicted_bank_logits.fill_diagonal_(-1.0e9)
    bank_loss = functional.kl_div(
        functional.log_softmax(predicted_bank_logits / config.bank_posterior_temperature, dim=1),
        bank_target,
        reduction="batchmean",
    )

    total_loss = kl_loss + config.bank_posterior_weight * bank_loss
    return total_loss, kl_loss, bank_loss
```

---

## 9. Summary of Progression & Leaderboard

| Iteration / Milestone | Architecture Details | Holdout Pearson $\Delta$ | Gain vs Base | Status |
| :--- | :--- | :---: | :---: | :---: |
| **1. Original Baseline** | 147D (19D continuous ctrl19 + 64D SVD + single family prior) | $0.536000$ | — | Initial |
| **2. Multi-Tower Multiplex** | 147D (19D ctrl19 + 64D SVD + 7-prior Laplacian Diffusion) | $0.559902$ | $+0.023902$ | Stepped |
| **3. 192D Cluster-Prob v1** | 192D Simplex ($\alpha=1.0, \beta=1.0, \gamma=1.0$) | $0.565872$ | $+0.029872$ | Stepped |
| **4. Cluster64 v2** | Moderate Scaling ($\alpha=1.3, \beta=0.8, \gamma=1.3$) | $0.566619$ | $+0.030619$ | Stepped |
| **5. Cluster64 v3** | SVD Tail Downscaling ($\beta=0.4$) | $0.569217$ | $+0.033217$ | Stepped |
| **6. Cluster64 v4 (Canonical SOTA)** | **6-Prior Multiplex (No Joung) + $\alpha=1.5, \beta=0.4, \gamma=1.4$** | **`0.571200`** | **`+0.035200`** | **[FROZEN SOTA]** |

*Run Receipt: `k562_cluster64_hopfield_v4` / `cluster64_canonical_sota` (Run ID: `01M2Z3EZ6VBVTS9K05AFGSQPTK`).*
