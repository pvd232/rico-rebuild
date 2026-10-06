# RICO methods: from perturbation data to predicted response

> The final MIL and Hopfield models use **zero control correction**. OT matching
> remains in the response targets. Control-predictor sections below describe
> the earlier distribution variant; current scores, checkpoints and retrieval
> settings are in [the frozen model summary](../ORIGINAL_SOURCE_MODELS.md).

For a perturbation $q$, both models combine measured training responses with biological priors to predict expression changes across 5,000 genes.

## 1. Common starting point

The prediction is an expression change across **5,000 response genes** in K562 cells. Measurements come from the Replogle genome-scale CRISPRi Perturb-seq atlas, aligned to the ordered GEARS response-gene panel. The expanded partition contains **1,703 FIT, 82 TUNE, and 272 HOLD perturbations**. FIT supplies the response library; TUNE selects checkpoints and retrieval settings. HOLD is a development evaluation set that has informed model development. [Input data][input-data].

For cell $c$ and gene $g$, raw counts $u_{cg}$ become library-size-normalized log expression:

$$ x_{cg}=\log\!\left(1+10^4\,u_{cg}/\sum_{g'}u_{cg'}\right). $$

The denominator spans the normalization gene universe. The reference population contains **10,576 non-targeting cells**, selected within five median absolute deviations on three quality measures: log total counts, log detected-gene counts, and the fraction of counts in the 20 most abundant genes. Control matching uses unbalanced optimal transport in a **20-dimensional control-program space**. This separates the perturbation response from differences in the cellular states represented by each population. [Input data][input-data].

For each measured perturbation, the treated mean, matched-control mean, and reference-control mean define

```math
\begin{aligned}
r_q &= \bar x_q-\bar x_{0,q}^{\mathrm{match}},\\
s_q &= \bar x_{0,q}^{\mathrm{match}}-\bar x_0,\\
\Delta_q &= r_q+s_q.
\end{aligned}
```

$r_q$ is the response relative to matched cellular states; $s_q$ is the control-state contribution. Both models predict a matched response and add a predicted control-state shift:

$$ \hat\Delta_q=\hat r_q+\hat s_q\in\mathbb R^{5{,}000}. $$

The output is a population-level response vector. Adding the reference-control mean gives the corresponding predicted expression profile.

### Biological priors

Priors describe the perturbed gene, its molecular neighbors, its regulatory environment, and its process memberships. Their numerical representations enter different parts of the predictor.

| Prior | Input representation | Role in the model |
|---|---|---|
| Functional annotations | $2{,}057\times6{,}757$ binary memberships | Family64 describes the association between gene memberships and FIT responses |
| Interaction evidence | Interaction112 from BioGRID, IntAct, HuRI, APID, Complex Portal, and ComPPI | Adds molecular relationships to the MIL gene descriptor |
| Gene and regulatory graph | 2,057 genes and 5,738 regulatory regions | Supplies neighboring response and regulatory context to the MIL student |
| GenePT | $2{,}057\times64$ gene-summary features | Adds text-derived gene information to graph nodes |
| Regional profiles | Two $5{,}738\times317\times16$ AlphaGenome arrays, plus measured features and availability indicators | Conditions gene states on regulatory evidence |
| Process memberships | 14,284 identifiers: 881 CORUM, 13,254 Reactome, and 149 mitochondrial pathways | Supplies signed process activity to the MIL response decoder |
| Control-state priors | 6,757 annotation + 128 physical PPI + 128 CORUM columns | Supplies the separate control Family64 and control-state predictor; mixed PPI/Joung diffusion is excluded |

The annotation vocabulary contains **676 HGNC groups, 5,628 GO terms, and 453 UniProt keywords**. GO comprises 1,279 molecular-function, 3,372 biological-process, and 977 cellular-component terms. Binary zero means an association is absent from the source collection. The regulatory graph contains 6,377 region–gene links and 16,049 regulator–region associations. HGNC identifiers join perturbation records and priors; ordered Ensembl identifiers define the response-gene axis. [Input data][input-data].

## 2. MIL: cells teach a gene-level predictor

The teacher summarizes observed FIT cell populations. The student learns to form a compatible query from a perturbation's biological descriptors and graph context. That query retrieves response coefficients, which a shared decoder combines with process activity to predict expression changes.

### Architecture

Solid arrows carry model inputs or predictions. The dashed arrow denotes training supervision.

```mermaid
flowchart TD
    F["FIT responses<br/>Cell features and response coefficients"]
    P["Biological priors<br/>Annotations, interactions, regulatory and process evidence"]
    T["Cell teacher<br/>Self-attention and pooling"]
    S["Gene student<br/>176D descriptor and graph context"]
    M[("FIT memory<br/>Keys, descriptors and coefficients")]
    R["Learned retrieval<br/>304D comparison space"]
    A["Process encoder<br/>32 shared response programs"]
    D["Shared response decoder<br/>Fixed 5,000 × 128 basis"]
    C["Control-state predictor<br/>Separate Family64 and CORUM inputs"]
    O["Final prediction<br/>Matched response + control shift"]

    F -->|"64D cell features"| T
    F -->|"response coefficients"| M
    P -->|"Family64 + Interaction112"| T
    C -->|"Control64 conditioning"| T
    T -->|"128D donor keys"| M
    P -->|"176D donor descriptors"| M
    T -.->|"key alignment"| S
    P -->|"gene descriptors and graph evidence"| S
    P -->|"memberships and role labels"| A
    P -->|"control-branch priors"| C
    S -->|"128D query + 176D descriptor"| R
    M -->|"donor keys, descriptors and values"| R
    R -->|"retrieved coefficients"| D
    A -->|"gene-wise process field"| D
    D -->|"matched response"| O
    C -->|"predicted control shift"| O

    class F,P source
    class T,S,R,A,D,C model
    class M memory
    class O output
    classDef source fill:#713f12,stroke:#fbbf24,color:#ffffff,stroke-width:2px
    classDef model fill:#312e81,stroke:#a5b4fc,color:#ffffff,stroke-width:2px
    classDef memory fill:#581c87,stroke:#d8b4fe,color:#ffffff,stroke-width:2px
    classDef output fill:#115e59,stroke:#5eead4,color:#ffffff,stroke-width:2px
    linkStyle default stroke:#64748b,stroke-width:2px
```

### 2.1 From priors to perturbation descriptors

The main annotation matrix has shape $2{,}057\times6{,}757$. Its columns encode HGNC groups, GO memberships, and UniProt keywords. FIT-supervised ridge regression maps these memberships to **Family64**:

$$ W_F=\arg\min_W\|A_{\mathrm{FIT}}^*W-Y_{64}^*\|_F^2+10^5\|W\|_F^2. $$

$A_{\mathrm{FIT}}^*$ contains FIT-standardized memberships, and $Y_{64}^*$ contains centered FIT response coordinates. $W_F\in\mathbb R^{6{,}757\times64}$. FIT-centered and scaled predictions give $F_q\in\mathbb R^{64}$. The teacher, student, and response proxies share this representation. Interaction112 adds $I_q\in\mathbb R^{112}$, giving

$$ z_q=[F_q;I_q]\in\mathbb R^{176}. $$

The main Family64 contains **zero CORUM columns**. The complete control-state predictor retains its **separate Family64, predictor weights, and existing CORUM inputs**. CORUM also remains available as process evidence. [Annotation formulation][mil-family].

### 2.2 From a cell population to a donor key

The FIT cell pool has shape $239{,}844\times64$. For perturbation $q$, the teacher receives cell features $B_q\in\mathbb R^{b_q\times64}$ and conditioning $t_q=[F_q;I_q;C_q]\in\mathbb R^{240}$, where $C_q$ is Control64.

Each cell becomes a 128-dimensional vector $\phi(b_{qc})$. The teacher's conditioning functions supply a feature-wise scale and shift:

$$ v_{qc}=(1+\gamma(t_q))\odot\phi(b_{qc})+\beta(t_q)\in\mathbb R^{128}. $$

Here $b_{qc}$ is cell $c$'s 64-dimensional input, and $\gamma,\beta$ are learned functions of the 240-dimensional perturbation descriptor. This is the affine conditioning principle described by [Perez et al. (2018), FiLM][film]: the same cell feature can contribute differently under different biological context.

Four-head self-attention then lets each cell representation incorporate information from the other cells. In the [attention formulation of Vaswani et al. (2017)][attention], learned query–key similarities weight value vectors; here the queries, keys, and values all come from the cell collection. Attention pooling produces

```math
\begin{aligned}
\alpha_{qc}&=\operatorname{softmax}_c\!\left(w^\top\tanh(Vh_{qc})\right),\\
p_q&=\sum_c\alpha_{qc}h_{qc},\qquad
k_q=\frac{p_q}{\|p_q\|_2}\in\mathbb R^{128}.
\end{aligned}
```

$h_{qc}$ is the contextualized cell vector; $V$ and $w$ are learned pooling parameters with shapes $128\times128$ and $128$, respectively. This learned weighted average follows [Ilse, Tomczak, and Welling (2018)][mil-paper]. It gives a fixed-size representation of a variable-size cell population and preserves invariance to cell order. RICO uses the representation for response regression.

The normalized pooled vector is the donor key. A separate head reads $p_q$ to predict 128 response coefficients. Training bags contain up to 192 cells; stored keys summarize the full available FIT collections. Direct reconstruction and response retrieval supervise the teacher. [Teacher][mil-teacher].

### 2.3 From gene context to retrieved coefficients

For the query perturbation, two graph-attention layers combine 64-dimensional gene response features with interaction and regulatory relationships. Eligible FIT neighbors contribute observed responses. Other gene nodes receive proxies formed from **16 eligible FIT donors**, weighted by Family64 similarity at temperature **0.18**, together with GenePT text features. Regulatory-region evidence supplies learned affine scale and shift functions on gene states.

The graph context enters the student's first hidden layer alongside $z_q$. Two 256-dimensional hidden layers produce a normalized query $u_q\in\mathbb R^{128}$. A learned matrix $M\in\mathbb R^{304\times304}$ compares query and donor representations:

```math
\begin{aligned}
e_q&=\operatorname{unit}\!\left(M[u_q;b_\eta(z_q)]\right),\\
e_j&=\operatorname{unit}\!\left(M[k_j;b_\eta(z_j)]\right),\\
w_{qj}&=\operatorname{softmax}_{j\in\mathcal D_q}(e_q^\top e_j/\tau),\\
\hat c_q&=\sum_{j\in\mathcal D_q}w_{qj}c_j\in\mathbb R^{128}.
\end{aligned}
```

$\operatorname{unit}(x)=x/\|x\|_2$. The balanced descriptor is $b_\eta(z)=\operatorname{unit}([e^{\eta/2}F;e^{-\eta/2}I])$, where the learned scalar $\eta$ sets the relative annotation and interaction contribution. The same matrix $M$ transforms both query and donor inputs, so the comparison geometry is shared. $\mathcal D_q$ contains eligible FIT donors; self and withheld donors receive zero weight. The stored coefficients $c_j$ and teacher keys $k_j$ each form a $1{,}703\times128$ bank. [Retrieval][mil-metric], [descriptor balance][mil-balance].

### 2.4 From coefficients and process activity to gene responses

Gene-to-process assignments and role labels define signed activities. Pooling gives $a_q\in\mathbb R^P$, where $P$ is the number of process groups. With learned maps $U\in\mathbb R^{P\times32}$ and $L\in\mathbb R^{128\times32}$, the fixed response basis $D\in\mathbb R^{5{,}000\times128}$ gives a gene-wise process field:

$$ p_q^{\mathrm{process}}=\operatorname{scale}\!\left((a_qU)(DL)^\top\right)\in\mathbb R^{5{,}000}. $$

The selected model uses direct process assignments with propagation depth zero. Scaling bounds the field magnitude. For response gene $g$, the shared decoder combines 128 coefficient–basis contributions with one process value:

$$ \hat r_{qg}=d_\theta([\,2\hat c_q\odot D_{g:};p_{qg}^{\mathrm{process}}\,]). $$

The decoder maps **129 inputs → 64 hidden coordinates → 128 paired features → one gene-response value**. Its paired activation has an exact linear component:

$$ \operatorname{SiLU}(h)-\operatorname{SiLU}(-h)=h. $$

Consequently, a shared decoder can preserve a calibrated linear contribution from the response factors while learning nonlinear modifications. The response-only initialization produces $2\hat c_qD^\top$; subsequent training retains unit linear gains on the supplied factors. The basis stays fixed, both decoder maps have spectral-norm bounds, and process gains share a bounded magnitude budget. These constraints keep the process field from arbitrarily dominating the retrieved response. [Process encoder][mil-program], [decoder][mil-decoder].

The complete control-state predictor supplies $\hat s_q\in\mathbb R^{5{,}000}$ from its separate biological representation. Its 7,269-column fitting design includes the existing CORUM block; its Family64, predictor weights, and control outputs remain part of the model. The final response is $\hat\Delta_q=\hat r_q+\hat s_q$. [Control inputs][mil-family], [prediction][mil-inference].

### 2.5 What training teaches the student

The student objective combines five terms:

| Term | What it teaches or constrains |
|---|---|
| Matched-response error | Retrieved coefficients decode toward the measured matched response |
| Global-response correlation | The final prediction follows the measured response pattern across genes |
| Teacher-key alignment | The gene-level query approaches the representation learned from its FIT cells |
| Ridge reconstruction | Student queries retain information that reconstructs FIT response targets |
| Matrix regularization | The learned retrieval transformation stays near an orthogonal map |

Local response and alignment terms use response-reliability weights. Teacher and student updates alternate, with teacher-derived donor keys refreshed between student passes. At inference, the query requires gene priors and graph context; observed query cells are unnecessary. [Objective][mil-objective], [training][mil-training].

The ridge auxiliary term asks whether student queries retain response information. For $N$ FIT perturbations, centered queries $Q_c\in\mathbb R^{N\times128}$ and targets $Y_c\in\mathbb R^{N\times5{,}000}$, its fitted map is

$$ W^*=(Q_c^\top Q_c/N+0.01I)^{-1}Q_c^\top Y_c/N. $$

An intercept restores the target mean. The reconstruction loss updates the queries while treating the fitted $W^*$ as fixed. The separate penalty $0.1\|M^\top M-I\|_F^2/304$ discourages distortion of the retrieval space. These auxiliary terms connect query geometry to response information alongside the direct prediction losses. [Ridge auxiliary][mil-reconstruction], [objective][mil-objective].

## 3. Hopfield: gene identity retrieves observed responses

The query contains a 64-dimensional Family64 descriptor. Donor keys contain observed-response descriptors. One shared encoder learns to place these two kinds of input in the same retrieval space. The expanded split uses **1,703 / 82 / 272** perturbations, and the original split uses **1,427 / 357 / 273**; each has separately fitted response transforms and encoder weights. [Model settings][hop-config].

Hopfield's own Family64 combines gene-family, PPI spectral, regulatory-diffusion, and CORUM priors. Grouped ridge regression maps these priors to 64 whitened directions of FIT response coefficients. FIT output centering and scaling, followed by a factor of 1.4, gives the query descriptor. It supplies a biological prediction of response relationships before the shared encoder learns the retrieval geometry. [Feature construction][hop-features], [prior sources][hop-priors].

### Architecture

The donor descriptor determines similarity; the stored measured residual supplies the prediction value.

```mermaid
flowchart TD
    F["FIT responses<br/>Measured matched residuals"]
    P["Biological priors<br/>Gene family, interactions, regulation, CORUM"]
    K["Donor response descriptor<br/>210 coefficients → decoded geometry → 64D"]
    E["Shared encoder<br/>192D input → 384 → 384 → 128D"]
    M[("FIT response memory<br/>128D keys and 5,000-gene residuals")]
    R["Hopfield retrieval<br/>Cosine similarity and top-k softmax"]
    C["Control-state predictor<br/>Predicted 5,000-gene shift"]
    O["Final prediction<br/>Weighted donor response + control shift"]

    F -->|"FIT-derived response coordinates"| K
    K -->|"64D donor response descriptor"| E
    P -->|"64D Family64 query"| E
    P -->|"separate control priors"| C
    E -->|"normalized donor embeddings"| M
    F -->|"measured response values"| M
    E -->|"normalized query embedding"| R
    M -->|"keys and response values"| R
    R -->|"weighted matched response"| O
    C -->|"predicted control shift"| O

    class F,P source
    class K,E,R,C model
    class M memory
    class O output
    classDef source fill:#713f12,stroke:#fbbf24,color:#ffffff,stroke-width:2px
    classDef model fill:#312e81,stroke:#a5b4fc,color:#ffffff,stroke-width:2px
    classDef memory fill:#581c87,stroke:#d8b4fe,color:#ffffff,stroke-width:2px
    classDef output fill:#115e59,stroke:#5eead4,color:#ffffff,stroke-width:2px
    linkStyle default stroke:#64748b,stroke-width:2px
```

### 3.1 From measured response to donor descriptor

Hopfield uses **210 response coefficients**, separately from MIL's 128-coordinate basis. Let $c_j\in\mathbb R^{210}$ describe donor $j$ and $B\in\mathbb R^{5{,}000\times210}$ be its response decoder. Ridge projection expresses measured matched residuals in these coordinates; the decoded response is $c_jB^\top$. The coefficient representation supplies donor geometry, while the measured 5,000-gene residual remains the stored prediction value. [Response projection][hop-features].

Centering across genes gives a coefficient-space metric. With $H=I-\mathbf1\mathbf1^\top/5{,}000$,

```math
\begin{aligned}
G&=B^\top HB=LL^\top,\\
(c_iL)(c_jL)^\top
&=(c_iB^\top)H(c_jB^\top)^\top.
\end{aligned}
```

The transformation $L$ therefore preserves inner products between gene-centered decoded profiles. A FIT-only SVD projection $P_{64}\in\mathbb R^{210\times64}$ retains 64 directions. The FIT column mean and standard deviation, $\mu_{\mathrm{FIT}},\sigma_{\mathrm{FIT}}\in\mathbb R^{64}$, then give

$$ d_j=0.2\,(c_jLP_{64}-\mu_{\mathrm{FIT}})\oslash\sigma_{\mathrm{FIT}}\in\mathbb R^{64}. $$

$\oslash$ denotes elementwise division. This is the selected **decoded_white** donor geometry: reduction and standardization follow decoded gene responses. [Donor transformation][hop-geometry].

### 3.2 From query and donor inputs to similarity

The query supplies **Family64** $F_q\in\mathbb R^{64}$; each donor supplies its **observed-response descriptor** $d_j\in\mathbb R^{64}$. These features enter distinct input blocks, identifying their query and donor roles. Let $x_q,x_j\in\mathbb R^{192}$ denote the corresponding encoder inputs.

The shared encoder maps **192 → 384 → 384 → 128**, with SiLU activations, LayerNorm, and final unit normalization:

$$ u_q=\operatorname{unit}(E_\theta(x_q)),\qquad k_j=\operatorname{unit}(E_\theta(x_j)),\qquad S_{qj}=u_q^\top k_j. $$

The encoder learns how an annotation-derived query corresponds to observed-response-derived donor keys. Its parameters are shared, while the occupied input blocks distinguish query and donor roles. [Encoder and prediction][hop-study].

### 3.3 Why softmax gives an associative readout

[Ramsauer et al. (2020)][hop-paper] connect modern Hopfield retrieval to attention. For a state $u\in\mathbb R^{128}$, stored keys $k_j\in\mathbb R^{128}$, and temperature $\tau>0$, the relevant energy, up to constants, is

$$ \mathcal E(u)=\tfrac12\|u\|_2^2-\tau\log\sum_j\exp(k_j^\top u/\tau). $$

Its stationary equation follows from

$$ \nabla\mathcal E(u)=u-\sum_j\operatorname{softmax}_j(k_j^\top u/\tau)\,k_j. $$

Thus similarity-dependent softmax weights define a weighted memory state. RICO uses those weights for a **single readout of separate response values**: each 128-dimensional key points to a measured 5,000-gene residual. This distinction explains how a compact similarity space produces a full expression response.

### 3.4 What training teaches the encoder

A fixed teacher distribution $T_{ij}$ assigns more probability to donors with higher Pearson similarity between decoded response profiles. The learned distribution uses temperature **0.065**, with FIT self donors excluded:

$$ P_{ij}=\operatorname{softmax}_{j\ne i}(S_{ij}/0.065). $$

Let $V\in\mathbb R^{N\times5{,}000}$ contain the measured FIT matched residuals. Training combines donor-neighborhood agreement with direct expression reconstruction:

$$ \mathcal L=\frac1N\sum_iD_{\mathrm{KL}}(T_i\|P_i)+\lambda\frac{\|PV-V\|_F^2}{N\cdot5{,}000}. $$

The teacher uses decoded-profile Pearson geometry with a softened temperature of approximately **0.06335** for the expanded split and **0.06392** for the original split. The fixed $\lambda$ makes the initial weighted reconstruction-gradient norm **0.1 times** the neighborhood-gradient norm. The first term teaches donor relationships; the second teaches their weighted combination to reproduce measured expression changes. [Teacher][hop-teacher], [objective and weighting][hop-loss].

### 3.5 From similarity to final prediction

At inference, the selected top-$k$ donors receive softmax weights at temperature **0.055**:

```math
\begin{aligned}
w_{qj}&=\operatorname{softmax}_{j\in\mathcal K_q}(S_{qj}/0.055),\\
\hat r_q&=\sum_{j\in\mathcal K_q}w_{qj}r_j,\\
\hat\Delta_q&=\hat r_q+\hat s_q.
\end{aligned}
```

The expanded model retains **1,600 donors**. On the original split, seeds 123457–123458 retain **600 donors**, and seed 123459 retains **1,600 donors**. Stored values are the measured 5,000-gene residuals, so the response readout is a convex mixture of donor responses. The predicted control shift has unit scale. [Retrieval settings][hop-config].

## 4. Presentation comparison

| Question | MIL | Hopfield |
|---|---|---|
| What represents a donor? | A cell-population key plus biological descriptor | A key encoded from decoded-response coordinates |
| What represents a new query? | Family64 + Interaction112 + response/regulatory graph context | Family64 |
| What does retrieval return? | A mixture of 128-dimensional response coefficients | A mixture of measured 5,000-gene residuals |
| How does the matched prediction form? | Shared nonlinear decoder with bounded process activity | Weighted sum of donor residuals |
| How does the global prediction form? | Add the separate predicted control-state shift | Add the separate predicted control-state shift |

## Reading the mechanisms

Start with **Ilse et al., §2.4** for learned pooling of a cell collection, then **Vaswani et al., §3.2** for query–key–value attention. **Perez et al., §2.1** explains the affine conditioning used in the MIL teacher and regulatory context. **Ramsauer et al., “New Energy and Update Rule”** connects softmax memory retrieval to the Hopfield formulation. The papers explain these operators; the model sources define their biological inputs, training objectives, and response readouts.

## Sources

- [MIL, seed 123464][mil-model] and the formulations linked beside each component.
- [Hopfield, training_warmer, seeds 123457–123459][hop-config] and the formulations linked beside each component.

[mil-model]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/models/direct_mil.json
[mil-family]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/FAMILY64_NO_CORUM_METHODS.md
[mil-teacher]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/teacher.py
[mil-metric]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/direct_identity_metric.py
[mil-program]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/programs.py
[mil-decoder]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/decoder.py
[mil-inference]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/inference.py
[mil-objective]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/objective.py
[mil-training]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/training.py
[hop-config]: https://github.com/pvd232/rico-rebuild/blob/13bd59cdade0978dff9105ce6a91c83d14e69e45/configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json
[hop-geometry]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/key_geometry.py
[hop-study]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/study.py
[hop-teacher]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/teacher_geometry.py
[hop-loss]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/validation_search.py
[input-data]: /Users/machina/Downloads/methods-input-data.txt
[mil-reconstruction]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/shared_program/reconstruction.py
[hop-features]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/strength_confirmation.py
[hop-priors]: https://github.com/pvd232/rico-rebuild/blob/168dc686e8e2109724dd968103b5193e97b5e1d4/src/rico/research/response_objective/crossfit.py
[mil-paper]: https://proceedings.mlr.press/v80/ilse18a.html
[attention]: https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf
[film]: https://cdn.aaai.org/ojs/11671/11671-13-15199-1-2-20201228.pdf
[hop-paper]: https://arxiv.org/pdf/2008.02217v1

[mil-balance]: https://github.com/pvd232/rico-rebuild/blob/ac8fbcf545154b0de326437f9129c08073780684/src/rico/domain/balanced_identity_metric.py
