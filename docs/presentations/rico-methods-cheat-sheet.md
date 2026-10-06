# RICO methods: presentation cheat sheet

> The final MIL and Hopfield models use **zero control correction**. OT matching
> remains in the response targets. Control-predictor sections below describe
> the earlier distribution variant; current scores, checkpoints and retrieval
> settings are in [the frozen model summary](../ORIGINAL_SOURCE_MODELS.md).

Both models predict the population-level expression change caused by a gene perturbation in K562 cells, across **5,000 response genes**.

## Inputs and response target

The Replogle Perturb-seq measurements use CP10k normalization followed by log1p. The expanded split contains **1,703 FIT / 82 TUNE / 272 HOLD perturbations**. FIT supplies measured donor responses; TUNE selects the model. HOLD has informed development.

For perturbation $q$, treated, matched-control, and reference-control means define

$$ r_q=\bar x_q-\bar x_{0,q}^{\mathrm{match}},\qquad s_q=\bar x_{0,q}^{\mathrm{match}}-\bar x_0,\qquad \Delta_q=r_q+s_q. $$

The model predicts the matched response $\hat r_q$ and adds the separate predicted control shift $\hat s_q$. Each vector has 5,000 coordinates. [Input data][inputs].

## MIL: cells teach a predictor built from gene priors

### Architecture

The dashed arrow supplies training supervision.

```mermaid
flowchart TD
    F["FIT cells and response coefficients"]
    P["Biological priors<br/>Annotations, interactions, regulation, processes"]
    T["Cell teacher<br/>64D cells → 128D population key"]
    S["Gene student<br/>176D descriptor + graph → 128D query"]
    M[("FIT memory<br/>Keys, descriptors, 128D coefficients")]
    R["Learned retrieval<br/>304D comparison space"]
    D["Process encoder and response decoder<br/>Fixed 5,000 × 128 basis"]
    C["Control-state predictor<br/>Separate Family64 + CORUM"]
    O["5,000-gene prediction<br/>Matched response + control shift"]

    F -->|"64D cell features"| T
    F -->|"128D response coefficients"| M
    P -->|"Family64 + Interaction112"| T
    C -->|"Control64 conditioning"| T
    P -->|"Family64 + Interaction112 and graph"| S
    T -->|"population keys"| M
    T -.->|"key alignment"| S
    P -->|"176D donor descriptors"| M
    S -->|"query + descriptor"| R
    M -->|"donor keys and coefficients"| R
    R -->|"retrieved coefficients"| D
    P -->|"signed process memberships"| D
    P -->|"control priors"| C
    D -->|"matched response"| O
    C -->|"control shift"| O

    class P,F source
    class T,S,R,D,C model
    class M memory
    class O output
    classDef source fill:#713f12,stroke:#fbbf24,color:#ffffff,stroke-width:2px
    classDef model fill:#312e81,stroke:#a5b4fc,color:#ffffff,stroke-width:2px
    classDef memory fill:#581c87,stroke:#d8b4fe,color:#ffffff,stroke-width:2px
    classDef output fill:#115e59,stroke:#5eead4,color:#ffffff,stroke-width:2px
    linkStyle default stroke:#64748b,stroke-width:2px
```

### Priors → teacher and student

**Family64** maps **6,757 HGNC, GO, and UniProt annotation columns → 64 coordinates** by FIT-supervised ridge regression. Teacher, student, and response proxies share it. Interaction112 gives the direct student descriptor $z_q=[F_q;I_q]\in\mathbb R^{176}$.

The teacher receives up to **192 cells × 64 features**, conditioned on **Family64 + Interaction112 + Control64 = 240 coordinates**. Affine conditioning and four-head self-attention precede learned pooling:

$$ \alpha_{qc}=\operatorname{softmax}_c(w^\top\tanh(Vh_{qc})),\qquad k_q=\operatorname{unit}\!\left(\sum_c\alpha_{qc}h_{qc}\right)\in\mathbb R^{128}. $$

Here $h_{qc}$ is a contextualized cell vector; $V,w$ are learned parameters; $\operatorname{unit}$ gives unit length. Stored donor keys summarize all available FIT cells. This variable-size population pooling follows [Ilse et al. (2018)][mil-paper].

The student combines the 176-dimensional descriptor with a two-layer gene/regulatory graph. GenePT, measured FIT responses, and **16-donor Family64 response proxies** supply node features; regulatory profiles condition gene states. Its output is a **128-dimensional query**. [MIL formulation][mil-family], [teacher][mil-teacher], [student][mil-student].

### Retrieval → response

A learned $304\times304$ map compares concatenated response and biological representations. Let $e_q,e_j$ be the normalized query and donor embeddings, and $c_j\in\mathbb R^{128}$ the stored donor coefficients:

$$ w_{qj}=\operatorname{softmax}_{j\in\mathcal D_q}(e_q^\top e_j/\tau),\qquad \hat c_q=\sum_{j\in\mathcal D_q}w_{qj}c_j. $$

$\mathcal D_q$ contains eligible FIT donors and $\tau$ is learned. Training excludes self and withheld donors. [Retrieval][mil-metric].

Signed CORUM, Reactome, and mitochondrial-process memberships produce **32 shared programs** and one bounded gene-wise field $p_{qg}$. With fixed basis $D\in\mathbb R^{5{,}000\times128}$, the shared decoder gives

$$ \hat r_{qg}=d_\theta([\,2\hat c_q\odot D_{g:};p_{qg}\,]),\qquad \hat\Delta_q=\hat r_q+\hat s_q. $$

The decoder uses **129 inputs → 64 hidden coordinates → paired SiLU → one value**. The identity $\operatorname{SiLU}(h)-\operatorname{SiLU}(-h)=h$ supports a calibrated linear contribution alongside nonlinear modification. [Process encoder][mil-program], [decoder][mil-decoder].

### Learning

The five student terms are matched-response error, final-response correlation, teacher-key alignment, ridge reconstruction, and retrieval-matrix regularization. They connect biological queries to cell-derived keys and measured responses. Query inference needs gene priors and graph context. [Objective][mil-objective].

**Control branch:** the complete predictor retains its separate Family64 and existing CORUM inputs. Main Family64 uses the 6,757 annotation columns; CORUM also enters the process branch. [Control inputs][mil-family].

## Hopfield: gene identity retrieves observed responses

### Architecture

```mermaid
flowchart TD
    P["Biological priors"]
    F["Measured FIT responses<br/>210 coefficients and 5,000-gene residuals"]
    K["Donor descriptor<br/>Decoded-response geometry → 64D"]
    E["Shared encoder<br/>192 → 384 → 384 → 128"]
    M[("FIT memory<br/>128D keys + measured residuals")]
    R["Hopfield retrieval<br/>Cosine similarity + top-k softmax"]
    C["Control-state predictor"]
    O["5,000-gene prediction<br/>Donor mixture + control shift"]

    F -->|"response coefficients"| K
    K -->|"64D donor response descriptor"| E
    P -->|"64D Family64 query"| E
    P -->|"separate control priors"| C
    E -->|"normalized donor keys"| M
    F -->|"measured response values"| M
    E -->|"normalized query"| R
    M -->|"keys and values"| R
    R -->|"weighted matched response"| O
    C -->|"control shift"| O

    class P,F source
    class K,E,R,C model
    class M memory
    class O output
    classDef source fill:#713f12,stroke:#fbbf24,color:#ffffff,stroke-width:2px
    classDef model fill:#312e81,stroke:#a5b4fc,color:#ffffff,stroke-width:2px
    classDef memory fill:#581c87,stroke:#d8b4fe,color:#ffffff,stroke-width:2px
    classDef output fill:#115e59,stroke:#5eead4,color:#ffffff,stroke-width:2px
    linkStyle default stroke:#64748b,stroke-width:2px
```

### Priors and responses → retrieval geometry

Hopfield's own Family64 combines gene-family, PPI, regulatory-diffusion, and CORUM priors through response-supervised ridge regression. Donor geometry uses **210 response coefficients** and a separate **$5{,}000\times210$ basis** $B$.

Gene-centering defines $H=I-\mathbf1\mathbf1^\top/5{,}000$. Factorizing $B^\top HB=LL^\top$ gives

$$ (c_iL)(c_jL)^\top=(c_iB^\top)H(c_jB^\top)^\top. $$

Thus coefficient-space similarity reflects decoded gene-response geometry. FIT-only SVD reduces it to 64 coordinates; column standardization and a factor of **0.2** give donor descriptor $d_j$. [Features][hop-features], [geometry][hop-geometry].

### Shared encoder → donor weights

The query supplies **Family64** $F_q$; each donor supplies its **64-dimensional response descriptor** $d_j$. These features enter distinct input blocks of the shared **192 → 384 → 384 → 128** encoder, identifying their query and donor roles. The encoder gives unit vectors $u_q,k_j$ and cosine similarity $S_{qj}=u_q^\top k_j$. [Encoder][hop-study].

Training uses temperature **0.065** and excludes self donors. It combines KL agreement with a decoded-response Pearson teacher and measured-response reconstruction. The reconstruction weight is calibrated to **0.1 times** the initial KL gradient norm. [Objective][hop-loss].

### Donor weights → final response

At inference, temperature **0.055** weights the top-$k$ donors:

$$ w_{qj}=\operatorname{softmax}_{j\in\mathcal K_q}(S_{qj}/0.055),\qquad \hat\Delta_q=\sum_{j\in\mathcal K_q}w_{qj}r_j+\hat s_q. $$

This is the softmax associative readout described by [Ramsauer et al. (2020)][hop-paper], with compact keys pointing to full response values. The matched prediction is a convex mixture of **measured 5,000-gene residuals**. Expanded: $k=1{,}600$. Original: $k=600$ for seeds 123457–123458 and $1{,}600$ for seed 123459. [Settings][hop-config].

**Presentation distinction:** MIL retrieves coefficients and combines them with process activity in a learned decoder. Hopfield directly combines measured donor responses. Both add the separate control-state prediction.

Model settings: [MIL, seed 123464][mil-model]; [Hopfield, training_warmer, seeds 123457–123459][hop-config].

[inputs]: /Users/machina/Downloads/methods-input-data.txt
[mil-family]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/FAMILY64_NO_CORUM_METHODS.md
[mil-teacher]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/teacher.py
[mil-student]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/model.py
[mil-metric]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/balanced_identity_metric.py
[mil-program]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/programs.py
[mil-decoder]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/decoder.py
[mil-objective]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/objective.py
[hop-config]: https://github.com/pvd232/rico-rebuild/blob/13bd59cdade0978dff9105ce6a91c83d14e69e45/configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json
[hop-features]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/strength_confirmation.py
[hop-geometry]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/key_geometry.py
[hop-study]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/study.py
[hop-loss]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/validation_search.py
[mil-paper]: https://proceedings.mlr.press/v80/ilse18a.html
[mil-model]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/models/direct_mil.json
[hop-paper]: https://arxiv.org/pdf/2008.02217v1
