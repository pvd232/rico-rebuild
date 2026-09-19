Training & Projection Procedure
Grouped Ridge Regression on Response Targets: Fit on the $N_{\text{fit}} = 1{,}070$ training genes to predict the $210$-dimensional response program coefficients $C_{\text{fit}} \in \mathbb{R}^{1070 \times 210}$: $$\hat{\beta} = \Big( X_{\text{fit}}^T X_{\text{fit}} + \operatorname{diag}(\mathbf{\lambda}) \Big)^{-1} X_{\text{fit}}^T C_{\text{fit}}$$ where $\lambda_{\text{ppi spectral}} = 0.25 \times 10{,}000 = 2{,}500$, and all other blocks use $\lambda = 1.0 \times 10{,}000 = 10{,}000$.
Prediction Across All Splits: $$\hat{C}{\text{split}} = X{\text{split}} \hat{\beta} \quad \text{for } \text{split} \in {\text{fit}, \text{tune}, \text{hold}}$$
64D SVD Reduction: Standardize $\hat{C}{\text{fit}}$ by its mean and variance, perform SVD ($\hat{C}{\text{fit}} = U \Sigma V^T$), and project all standardized splits onto the top 64 right-singular vectors $V_{64} \in \mathbb{R}^{210 \times 64}$: $$\text{old fam} {\text{ split}} = \operatorname{standardize}(\hat{C}{\text{split}}) \cdot V_{64}$$

```mermaid
flowchart TD
    subgraph Inputs
        A1["GO TF-IDF / SVD"]
        A2["STRING PPI Adjacency"]
        A3["AlphaGenome Regulatory Tracks"]
        B1["Gene Family (HGNC)"]
        B2["Subcellular (Jensen)"]
    end

    subgraph Step 1: Shared SupCon Encoder (v1565)
        A1 & A2 & A3 --> S1["Supervised Contrastive Loss (SupCon)"]
        S1 --> E256["E256 Latent Embedding (256D)"]
    end

    subgraph Step 2: Multi-Modal Base Matrix
        E256 & B1 & B2 & A2 & A3 --> X_base["X_base = [E256, structured, gene_family, subcell]"]
    end

    subgraph Step 3: Neural Completion (v1588)
        Y_sparse["Sparse Mechanistic GRN Rows (v1584)"]
        X_base & Y_sparse --> R1["Closed-Form Ridge (alpha=10.0) ==> grn_ppr_src (256D)"]
        X_base & Y_sparse --> R2["Closed-Form Ridge (alpha=10.0) ==> grn_ppr_snk (256D)"]
        X_base & Y_sparse --> M1["3-Layer MLP (1024-dim, 260 epochs) ==> grn_ripple (256D)"]
    end

    subgraph Step 4: Step00 Family64 Input (v1938)
        R1 --> J1["Mislabeled: 'joung_ppr_src'"]
        R2 --> J2["Mislabeled: 'joung_ppr_snk'"]
        M1 --> J3["Mislabeled: 'joung_ripple'"]
    end
```



1. What is Personalized PageRank (PPR)?
Standard PageRank models a "random surfer" wandering across a web network: at each step, with probability $(1 - \alpha)$, they follow an outgoing link, and with probability $\alpha$, they teleport to a completely random page on the internet.

In Personalized PageRank (PPR) (also called Random Walk with Restart):

When the surfer teleports, they do not jump to a random node in the graph; they jump specifically back to the query/seed gene $i$ (the perturbed gene).
Mathematically, the random walk evolves iteratively as: $$p^{(t+1)} = \alpha e_i + (1 - \alpha) p^{(t)} M$$ where $e_i$ is a one-hot indicator for gene $i$, $M = D^{-1}A$ is the row-normalized transition matrix, and $\alpha = 0.15$ is the restart probability.
Outcome: The steady-state vector $p$ measures the global sphere of influence or network proximity of all genes relative to the perturbed gene $i$.
2. What are PPR Source vs. PPR Sink?
Gene Regulatory Networks (GRNs) are directed: edges point from transcription factors (TFs) to their target genes ($\text{TF} \to \text{Target}$).

Operator	Transition Matrix ($M$)	Direction of Walk	Biological Interpretation	What It Answers
PPR Source (ppr_src)	$M_{\text{fwd}} = D_{\text{out}}^{-1} A$	Forward ($\text{TF} \to \text{Target} \to \dots$)	Downstream Effector Footprint: Walks downstream along regulatory cascades.	"If gene $i$ is perturbed, what downstream regulatory pathways and genes will be impacted?"
PPR Sink (ppr_snk)	$M_{\text{rev}} = D_{\text{in}}^{-1} A^T$	Backward ($\text{Target} \leftarrow \text{TF} \leftarrow \dots$)	Upstream Controller Vulnerability: Walks backward against regulatory arrows.	"What master transcription factors and upstream controllers regulate gene $i$?"
3. What is Ripple?
While PPR iterates until asymptotic steady-state convergence ($30+$ iterations) over the entire connected graph (which can blur tight local communities), Ripple is a localized, exponentially damped $L$-hop neighborhood expansion ($L=4$ hops, damping $\gamma=0.5$):

$$W = D_{\text{out}}^{-1/2} A D_{\text{in}}^{-1/2}, \qquad \mathbf{Ripple}(i) = \sum_{\ell=1}^L \gamma^\ell (e_i W^\ell)$$

$\ell=1$: Immediate direct binding partners ($50%$ weight).
$\ell=2$: 2-hop immediate intermediaries ($25%$ weight).
$\ell=3, 4$: 3-hop and 4-hop local cascades ($12.5%$ and $6.25%$ weight).
Outcome: It captures high-resolution local graph geometry without washing out localized modular complexes.
4. How Proposed Graphs Differ from Legacy in Actual Implementation
In human biology, only $\sim 20\text{--}30%$ of perturbations in K562 are transcription factors with outgoing edges in GRN databases (DoRothEA/CollecTRI). Out of 2,057 perturbations, $\sim 70%$ are "orphan" nodes with $d_{\text{out}} = 0$.

```mermaid
flowchart TD
    subgraph Legacy MANTRA v1588 (Neural Completion)
        L1["Sparse GRN (DoRothEA/CollecTRI)"] --> L2["Compute PPR on ~550 Covered TFs"]
        L3["Raw Inputs (GO, STRING, AG, Subcell)"] --> L4["SupCon Multi-Task Encoder (v1565)"]
        L4 --> L5["1024D MLP / Ridge Completion"]
        L2 --> L5
        L5 --> L6["Impute ~1,500 Missing Rows (Double-Counted Leakage)"]
    end
    subgraph Proposed Clean Multiplex Closed-Form
        P1["CollecTRI GRN (Directed)"] --> P3["Coupled Multiplex Graph: A_joint = (1-γ)A_PPI + γA_GRN"]
        P2["STRING PPI (Undirected, >99.8% Gene Coverage)"] --> P3
        P4["Prior-Weighted Restarts (Homology Kernel)"] --> P5["Closed-Form PPR & Ripple on ALL 2,057 Genes"]
        P3 --> P5
        P5 --> P6["Randomized SVD (256D) (Pure Closed-Form, Zero MLPs)"]
    end
```
Legacy Implementation (v1588):
Computed PPR/Ripple only on the $\sim 550$ covered genes.
Used a 1024-dim MLP / Ridge regression on top of a multi-task Supervised Contrastive (SupCon) encoder (v1565) to "hallucinate" the missing 1,500 rows.
Problem: The SupCon encoder had already seen GO terms, STRING PPI, and AlphaGenome, which meant those priors were circular and double-counted when fed back into family64.
Proposed Clean Multiplex Closed-Form Implementation:
Coupled Multiplex Graph: Couples the directed GRN with STRING PPI ($>99.8%$ coverage): $$A_{\text{joint}} = (1 - \beta) A_{\text{PPI}} + \beta A_{\text{GRN}}$$ Non-TF genes diffuse locally through their physical interaction complexes before entering regulatory cascades, guaranteeing smooth graph coverage for all 2,057 perturbations.
Homologous Restarts: For orphan genes without direct edges, restart teleportation is distributed across functional homologues ($K_{\text{homology}}$ from gene_family / protein_domains).
Zero Neural Completion: Computed strictly in closed-form via sparse GPU matrix multiplications and randomized SVD to 256D.
Implementation Plan