# TriBioNode v2: A Tri-Modal Hierarchical Graph-Spatial Deep Learning Framework with Dynamic Attention Gating and Epistemic Uncertainty for Molecular Property Prediction

**Collaborators**$^1$  
$^1$*Department of Computer Science and Engineering*  
*October 21, 2026*

---

## Abstract

Developing a new medicine takes 12 to 15 years, and most candidate compounds still fail in clinical trials because of unexpected toxicity or poor absorption in the human body. Predicting molecular properties with computer models before synthesis helps researchers filter out weak compounds early and reduce experimental cost. Deep learning and self-supervised learning have improved molecular property prediction, yet most existing models rely on only one view of a molecule, such as a 1D text string or a 2D atom graph. Relying on a single representation limits the chemical information available to the model. Many graph models also pay little attention to multi-atom functional groups and 3D molecular shapes, even though both directly affect how a molecule dissolves, crosses membranes, or binds to a protein target. Furthermore, existing multi-view models usually combine features with fixed weights and do not estimate how confident the model is on unfamiliar molecules. To address these problems, we propose TriBioNode v2, a tri-modal deep learning framework for molecular property prediction. TriBioNode v2 combines three views of a molecule: a 1D SMILES sequence encoder, a 2D hierarchical graph encoder that represents ring positions and functional groups as nodes, and a 3D geometric encoder that measures spatial distances between atoms. During training, a contrastive learning objective aligns the three views in a shared space, a dynamic attention gating module adjusts the weight of each view for every input molecule, and a five-model deep ensemble estimates prediction uncertainty. Experiments across 16 benchmark datasets from MoleculeNet and Therapeutics Data Commons (TDC), along with ablation tests and molecular case studies, show that TriBioNode v2 improves prediction accuracy over single-view and dual-view baselines while providing calibrated uncertainty estimates for drug discovery.

**Index Terms:** Contrastive learning, molecular property prediction, multi-modal molecular representation, dynamic attention gating, uncertainty estimation.

---

## 1. Introduction

Molecular property prediction is a central task in drug discovery [1]. Accurately predicting the physical, chemical, and biological properties of candidate molecules helps researchers identify promising compounds early, lower development costs, and shorten the drug discovery pipeline [2, 3]. Computer-aided drug design (CADD) methods, including quantitative structure-activity relationship (QSAR) and ADMET models, offer a fast alternative to wet-lab assays and help lower the failure rate of candidate drugs [4, 5]. Early computational methods relied on hand-crafted descriptors designed by domain experts [6]. In recent years, deep learning models that learn molecular representations directly from chemical data have drawn wide interest [7]. These models take several types of molecular inputs, including Simplified Molecular-Input Line-Entry System (SMILES) text sequences [8–12], 2D molecular graphs [13–15], and 3D molecular coordinates [16–20]. Because a SMILES string is a 1D linear character sequence [8], it does not directly encode ring topology or 3D spatial distances between atoms. A 2D molecular graph represents atoms as nodes and chemical bonds as edges, which captures how atoms connect across the molecule [21–23]. At the same time, because SMILES sequences follow a formal grammar similar to natural language, sequence encoders such as Transformers and pre-trained chemical language models [9–12] can learn chemical syntax and atom co-occurrence patterns from large unlabeled databases.

Graph neural networks (GNNs) and 3D geometric networks have been widely applied to molecular structure modeling. GNNs gather messages from neighboring atoms to update node representations and encode bond connectivity [4, 13, 14]. Standard atom-level GNNs, however, pass information only across direct bonds and often miss larger functional groups and ring substitution patterns that govern reactivity and solubility [15, 30, 31]. Meanwhile, 3D geometric networks measure interatomic distances in physical space [16–20, 24], which are necessary for predicting quantum and steric properties, though pure 3D models do not use text-based pre-training. Most existing methods extract features from only one representation or concatenate two views with fixed weights [25–29, 32], even though combining 1D sequences, 2D functional-group graphs, and 3D shapes with molecule-specific weights captures more structural information than any single representation. Most predictors also output a single point estimate without measuring model uncertainty on unfamiliar molecular skeletons [33, 34].

In this study, we present TriBioNode v2, a tri-modal deep learning framework for molecular property prediction that couples 1D SMILES sequences, 2D hierarchical functional-group graphs, and 3D spatial conformations. TriBioNode v2 processes each molecule through a pre-trained chemical language encoder, a hierarchical graph encoder with multi-channel ring links and functional-group motif nodes, and a 3D equivariant geometric encoder. A tri-modal contrastive loss maximizes consistency among the three views of the same molecule, a dynamic attention gate assigns view weights for each input molecule, and a five-model ensemble estimates epistemic uncertainty. Comparative experiments, ablation studies, and case analyses across 16 benchmark datasets show that each module contributes to prediction accuracy and that TriBioNode v2 generalizes reliably to new molecular scaffolds.

---

## 2. Related Work

Molecular representation learning has progressed from single-view sequence and graph encoders to 3D geometric networks and multi-view architectures that combine multiple chemical descriptions.

### 2.1 Unimodal Molecular Encoders

Each single-view molecular encoder is shaped by the format of its input representation. Sequence-based models treat SMILES strings as chemical text sentences [8]. Early sequence predictors used Recurrent Neural Networks (RNNs) and Bidirectional LSTMs to read character sequences in both directions [10]. Following the introduction of the Transformer [35], researchers pre-trained language models on tens of millions of unlabeled SMILES strings with Masked Language Modeling (MLM), where the model predicts masked tokens from context. SMILES-BERT [9] and ChemBERTa [11] learn chemical valency rules and common atom patterns from large text databases, and MultiGran-SMILES [12] reads SMILES strings at the atom, functional-group, and whole-molecule levels. Even so, 1D sequence models flatten 3D molecular shapes and ring strain into text strings and lose direct 3D interatomic distances.

Graph Neural Networks (GNNs) represent molecules as 2D graphs $G=(V, E)$ with atom nodes $V$ and bond edges $E$. Graph Convolutional Networks (GCN) [21] and Graph Attention Networks (GAT) [22] update each atom by aggregating features from its directly bonded 1-hop neighbors. Directed Message Passing Neural Networks (D-MPNN) [4] pass messages along directed bonds to prevent signal tottering across the same bond, while GROVER [14] pre-trains graph Transformers on molecular subgraphs. Standard atom-level MPNNs are bounded by the 1-Weisfeiler-Lehman (1-WL) graph isomorphism test [23], so 1-hop message passing cannot easily distinguish non-local ring substitution patterns (*ortho*, *meta*, and *para* isomers) without stacking many layers, which causes over-smoothing and over-squashing [30]. Flat atom-by-atom graphs also do not group atoms into functional motifs or pharmacophores [15, 31, 36].

To capture 3D molecular shape directly, geometric deep learning models take 3D Cartesian atomic coordinates $\mathbf{R} \in \mathbb{R}^{N \times 3}$ as input. SchNet [16] introduced continuous-filter convolutions over pairwise Euclidean distances between atoms. DimeNet++ [24] added bond-angle directional message passing with spherical Bessel functions, and TorchMD-NET [37] built equivariant Transformers for molecular dynamics simulations. Satorras et al. proposed $E(n)$-Equivariant Graph Neural Networks (EGNN) [18], where rotating or translating a molecule in 3D space transforms its coordinate vectors identically while leaving scalar property predictions unchanged, avoiding expensive spherical harmonic calculations. Pre-trained 3D models such as GEM [19] and Uni-Mol [20] show the value of 3D geometric features, but purely 3D models remain sensitive to inaccuracies in calculated conformer coordinates and do not use large-scale SMILES language pre-training.

### 2.2 Multi-Modal and Cross-View Representation Learning

Because each single-view encoder misses structural details captured by other views, recent studies combine multiple representations of a molecule. Cross-view models such as GraphMVP [28] and MolCLR [38] use contrastive learning to align 2D graph topology with 3D geometry, while Yang et al. [29] combine physical descriptors with chemical graph features. Table 1 compares TriBioNode v2 with six multi-view and substructure models from recent literature.

#### Table 1: Comparison of Multi-View and Substructure Models with TriBioNode v2

| Model / Paper | Modality Views | Language Model | Substructure Graph | 3D Conformer | Contrastive SSL | Fusion Type | Epistemic UQ | Core Benchmark (BBBP / BACE / ESOL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MSGG** [30] | 2D Substructure | None | 8-Ch. Positional | None | None | Channel Sum | None | 75.3%* / 87.4% / 0.591 RMSE |
| **DV-IS** [26] | 1D Seq + 2D Image | SMILES Transf. | None | None | None | Cross-Layer Attn | None | 92.4% / 87.2% / 0.684 RMSE |
| **MvMRL** [32] | 1D Seq + 2D Graph + FP | Shallow TextCNN | None | None | None | Sequential Attn | None | 93.5% / 88.1% / 0.628 RMSE |
| **AEGNN-M** [25] | 2D Graph + 3D Conf | None | None | $E(3)$-EGNN | None | Spatial Attention | None | 91.8% / 85.9% / 0.612 RMSE |
| **PG-DERN** [31] | 2D Node + Subgraph | None | BRICS Subgraph | None | None | Relation Graph | None | 81.6% (Tox21 Few-Shot) |
| **MMCL** [27] | 1D Seq + 2D Graph | ChemBERTa | BRICS Subgraph | None | InfoNCE ($\mathcal{L}_{\text{CL}}$) | Static Concat | None | 94.2% / 88.9% / 0.578 RMSE |
| **TriBioNode v2 (Ours)** | **1D + 2D + 3D Tri-Modal** | **ChemBERTa-2** | **8-ch MSGG + BRICS** | **$E(3)$-EGNN (RBF)** | **Tri-Modal InfoNCE** | **Dynamic Attention** | **Deep Ensemble** | **95.6% / 90.4% / 0.542 RMSE** |

Among the methods in Table 1, MSGG [30] builds an 8-channel substructure graph that records *ortho*, *meta*, and *para* ring positions through multi-channel adjacency matrices, but it omits 1D language pre-training and 3D molecular coordinates. DV-IS [26] combines 2D rendered molecule drawings with 1D SMILES strings using Vision Transformers and cross-layer attention, though image pixels can introduce drawing artifacts and omit explicit bond graphs and 3D coordinates. Similarly, MvMRL [32] fuses a shallow 1D TextCNN on SMILES strings, a multi-scale 2D GAT graph encoder, and Morgan circular fingerprints through sequential cross-attention, without a pre-trained language backbone or 3D spatial geometry.

Other recent architectures pair 2D graphs with 3D conformers or fragment subgraphs. AEGNN-M [25] combines 2D molecular graphs with a 3D $E(3)$-equivariant spatial network using multi-head attention, but it omits pre-trained 1D chemical language representations. PG-DERN [31] uses BRICS chemical fragmentation rules to build a two-level atom-and-motif graph network, yet stays within 2D graph topology without 1D language or 3D geometry. MMCL [27] aligns 1D sequence embeddings with 2D BRICS hierarchical graph embeddings using an InfoNCE contrastive loss, but it concatenates the views with fixed weights and omits 3D conformers. TriBioNode v2 addresses these gaps by combining 1D pre-trained ChemBERTa language features, 2D multi-scale graphs with 8-channel MSGG isomerism and BRICS motifs, and 3D $E(3)$-equivariant conformers through input-dependent dynamic attention gating.

### 2.3 Epistemic Uncertainty Quantification in Virtual Screening

Prediction uncertainty in molecular machine learning has two sources [39]: aleatoric uncertainty, which comes from measurement noise in laboratory assays, and epistemic uncertainty, which reflects how unfamiliar the model is with a molecule when similar structures were scarce in the training data. In large-scale virtual screening, many candidate molecules have novel ring scaffolds (out-of-distribution, or OOD, structures) that differ from the training set. Standard neural networks output single-number predictions even on unfamiliar scaffolds, which can produce false positives.

Common methods for estimating uncertainty include Monte Carlo Dropout [39], Bayesian Neural Networks (BNNs), Evidential Deep Learning [33], and Deep Ensembles [40]. Hirschfeld et al. [34] showed that Monte Carlo Dropout and single-pass evidential networks often underestimate uncertainty on new chemical scaffolds, whereas Deep Ensembles trained with Gaussian Negative Log-Likelihood (NLL) give better-calibrated uncertainty estimates under scaffold shifts. TriBioNode v2 therefore uses a five-member Deep Ensemble head that separates epistemic variance from experimental noise so researchers can flag unfamiliar molecules.

---

## 3. Methodology

Figure 1 shows the workflow of TriBioNode v2. For each input molecule, TriBioNode v2 encodes the structure through three encoders (View 1 for 1D text sequences, View 2 for 2D hierarchical graphs, and View 3 for 3D spatial conformers), aligns the three vectors with a tri-modal contrastive loss, weights and combines them through a dynamic attention gate and Cross-Modal Transformer, and predicts both the target property and its epistemic uncertainty with a Deep Ensemble head.

### 3.1 View 1: 1D Chemical Language Transformer Encoder

Given a molecular SMILES string $S = (t_1, t_2, \dots, t_L)$ of $L$ tokens extracted by Byte-Pair Encoding (BPE), View 1 reads the linear chemical formula as a sequence of text tokens. Following SMILES-BERT [9] and MultiGran-SMILES [12], each token embedding $\mathbf{e}_{\text{tok}}(t_i)$ is added to a learned position embedding $\mathbf{e}_{\text{pos}}(i)$ and passed through a 12-layer pre-trained ChemBERTa Transformer backbone [11]:

$$\mathbf{H}_{\text{seq}}^{(0)} = \left[\mathbf{e}_{\text{tok}}(t_i) + \mathbf{e}_{\text{pos}}(i)\right]_{i=1}^L \in \mathbb{R}^{L \times d_{\text{model}}} \tag{1}$$

$$\mathbf{H}_{\text{seq}}^{(l)} = \text{TransformerLayer}\left(\mathbf{H}_{\text{seq}}^{(l-1)}\right), \quad l \in \{1, \dots, 12\} \tag{2}$$

where the hidden dimension is $d_{\text{model}} = 768$. Averaging the final-layer token vectors across all $L$ positions gives a sequence summary vector:

$$\overline{\mathbf{H}}_{\text{seq}} = \frac{1}{L} \sum_{i=1}^L \mathbf{H}_{\text{seq}, i}^{(12)} \in \mathbb{R}^{d_{\text{model}}} \tag{3}$$

which is projected into the shared 256-dimensional representation space ($d_h = 256$) using a linear layer and Layer Normalization:

$$\mathbf{h}_{\text{seq}} = \text{LayerNorm}\left(\mathbf{W}_{\text{seq}} \overline{\mathbf{H}}_{\text{seq}} + \mathbf{b}_{\text{seq}}\right) \in \mathbb{R}^{d_h} \tag{4}$$

As shown in Figure 2, the self-attention weights of the View 1 language encoder concentrate on polar heteroatoms ($\text{-OH}$, $\text{-Cl}$, $\text{N}$) and ring-closure branches that affect solubility and bioactivity.

### 3.2 View 2: 2D Multi-Scale Hierarchical Graph Encoder

View 2 models 2D chemical bonding at two structural scales: individual atoms linked by multi-channel ring relationships, and larger functional-group motifs connected in a bipartite graph (Figure 3).

Let $G = (V, E)$ represent the 2D molecular graph with $N = |V|$ heavy atoms and $|E|$ covalent bonds. Each atom $i \in V$ starts with a 71-dimensional chemical feature vector $\mathbf{x}_i \in \mathbb{R}^{71}$ encoding its atomic number, hybridization state, aromaticity, formal charge, implicit valence, and chirality tag, while each covalent bond $(i, j) \in E$ has a 10-dimensional bond feature vector $\mathbf{e}_{ij} \in \mathbb{R}^{10}$. Standard 2D graph networks pass messages only along direct 1-hop bonds, making it difficult to distinguish isomers where substituents sit at different positions on the same ring. Following the Multichannel Substructure Graph (MSGG) design [30], View 2 builds an 8-channel connectivity tensor $\mathbf{A} \in \mathbb{R}^{N \times N \times 8}$ that links atoms across eight structural relationships $c \in \{1, \dots, 8\}$: (1) *ortho* ring positions (1,2-substitution), (2) *meta* ring positions (1,3-substitution), (3) *para* ring positions (1,4-substitution), (4) fused ring junctions, (5) spiro ring junctions (two rings sharing one atom), (6) bridged ring systems, (7) conjugated $\pi$-electron paths, and (8) standard aliphatic covalent bonds. At graph layer $l$, each atom $i$ gathers messages across all eight channels and updates its hidden state $\mathbf{h}_i^{(l)}$ through a Gated Recurrent Unit (GRU):

$$\mathbf{m}_i^{(l)} = \sum_{c=1}^8 \sum_{j \in \mathcal{N}_c(i)} \mathbf{A}_{ij, c} \cdot \text{MLP}_c^{(l)}\left(\left[\mathbf{h}_i^{(l)} \parallel \mathbf{h}_j^{(l)} \parallel \mathbf{e}_{ij}\right]\right) \tag{5}$$

$$\mathbf{h}_i^{(l+1)} = \text{GRU}\left(\mathbf{h}_i^{(l)}, \mathbf{m}_i^{(l)}\right) \tag{6}$$

where $\parallel$ denotes vector concatenation and $\mathcal{N}_c(i)$ is the set of neighbor atoms connected to atom $i$ in channel $c$.

To represent multi-atom chemical building blocks directly, View 2 also decomposes each molecule into $K$ functional-group fragments $M = \{m_1, m_2, \dots, m_K\}$ using Breaking of Retrosynthetically Interesting Chemical Substructures (BRICS) cleavage rules [15, 31, 41]. Following Structure-Aware Transformers (SAT) [42], an atom-to-motif membership matrix $\mathbf{B} \in \mathbb{R}^{N \times K}$ records which atoms belong to which motif ($B_{ik} = 1$ if atom $i$ is in motif $m_k$, and $0$ otherwise). Each motif vector $\mathbf{u}_k^{(0)}$ is initialized by averaging the final atom vectors of its member atoms and is updated across motifs using Multi-Head Self-Attention (MHA):

$$\mathbf{u}_k^{(0)} = \frac{1}{\sum_{i=1}^N B_{ik}} \sum_{i=1}^N B_{ik} \mathbf{h}_i^{(L_{\text{atom}})} \tag{7}$$

$$\mathbf{U}^{(l+1)} = \text{MHA}\left(\mathbf{U}^{(l)}\mathbf{W}_Q, \mathbf{U}^{(l)}\mathbf{W}_K, \mathbf{U}^{(l)}\mathbf{W}_V\right) \tag{8}$$

View 2 then averages the atom-level vectors into $\mathbf{h}_{\text{atom}}$ and the motif-level vectors into $\mathbf{h}_{\text{motif}}$, concatenates them into $\mathbf{h}_{\text{hier}} = [\mathbf{h}_{\text{atom}} \parallel \mathbf{h}_{\text{motif}}] \in \mathbb{R}^{2d_h}$, and projects the combined vector into the shared 256-dimensional space:

$$\mathbf{h}_{\text{atom}} = \frac{1}{N}\sum_{i=1}^N \mathbf{h}_i^{(L_{\text{atom}})}, \quad \mathbf{h}_{\text{motif}} = \frac{1}{K}\sum_{k=1}^K \mathbf{u}_k^{(L_{\text{motif}})} \tag{9}$$

$$\mathbf{h}_{\text{graph}} = \text{LayerNorm}\left(\mathbf{W}_{\text{graph}} \mathbf{h}_{\text{hier}} + \mathbf{b}_{\text{graph}}\right) \in \mathbb{R}^{d_h} \tag{10}$$

Combining atom-level MSGG channels with motif-level attention allows $\mathbf{h}_{\text{graph}}$ to retain both local bond connectivity and functional group structure.

### 3.3 View 3: 3D Spatial Conformer EGNN Encoder

To represent 3D molecular shape, View 3 generates initial 3D Cartesian coordinates $\mathbf{R} = [\mathbf{r}_1, \dots, \mathbf{r}_N]^T \in \mathbb{R}^{N \times 3}$ for all $N$ atoms using RDKit's Experimental-Torsion Distance Geometry (ETKDGv3) algorithm and relaxes the geometry with the Merck Molecular Force Field (MMFF94) [43].

A molecule's physical properties stay unchanged when the molecule is rotated, reflected, or translated in 3D space, a symmetry known as $E(3)$ invariance. View 3 preserves this symmetry using an $E(3)$-Equivariant Graph Neural Network (EGNN) [18, 25] with smooth distance features [19, 37] (Figure 4). First, the Euclidean distance $d_{ij} = \|\mathbf{r}_i - \mathbf{r}_j\|_2$ between each pair of atoms $(i, j)$ is expanded across $K_{\text{RBF}} = 32$ Gaussian Radial Basis Function (RBF) kernels spaced evenly from $0$ to $10\text{ \AA}$:

$$\mathbf{e}_{ij}^{\text{RBF}} = \left[\exp\left(-\gamma (d_{ij} - \mu_k)^2\right)\right]_{k=1}^{K_{\text{RBF}}}, \quad \mu_k \in [0, 10]\text{ \AA} \tag{11}$$

Each equivariant layer $l$ updates the rotation-invariant atom feature vector $\mathbf{s}_i^{(l)}$ and the 3D coordinate vector $\mathbf{r}_i^{(l)}$:

$$\mathbf{m}_{ij}^{(l)} = \phi_m\left(\mathbf{s}_i^{(l)}, \mathbf{s}_j^{(l)}, \mathbf{e}_{ij}^{\text{RBF}}, \mathbf{e}_{ij}^{\text{bond}}\right) \tag{12}$$

$$\mathbf{r}_i^{(l+1)} = \mathbf{r}_i^{(l)} + \frac{1}{N-1} \sum_{j \neq i} (\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)}) \cdot \phi_r\left(\mathbf{m}_{ij}^{(l)}\right) \tag{13}$$

$$\mathbf{s}_i^{(l+1)} = \mathbf{s}_i^{(l)} + \phi_s\left(\mathbf{s}_i^{(l)}, \sum_{j \neq i} \mathbf{m}_{ij}^{(l)}\right) \tag{14}$$

where $\phi_m, \phi_r,$ and $\phi_s$ are multi-layer perceptrons (MLPs). Averaging the final scalar atom states $\overline{\mathbf{s}} = \frac{1}{N} \sum_{i=1}^N \mathbf{s}_i^{(L_{\text{3D}})} \in \mathbb{R}^{d_s}$ and applying a linear projection with Layer Normalization produces the rotation-invariant 3D conformer embedding:

$$\mathbf{h}_{\text{conf}} = \text{LayerNorm}\left(\mathbf{W}_{\text{conf}} \overline{\mathbf{s}} + \mathbf{b}_{\text{conf}}\right) \in \mathbb{R}^{d_h} \tag{15}$$

In the Multi-View Complementarity Matrix (Figure 5), the 3D conformer vector $\mathbf{h}_{\text{conf}}$ shows low correlation with the 1D sequence vector $\mathbf{h}_{\text{seq}}$ and the 2D graph vector $\mathbf{h}_{\text{graph}}$, indicating that 3D geometry adds spatial information not present in 1D text or 2D bonds.

### 3.4 Multi-Modal Contrastive Alignment ($\mathcal{L}_{\text{CL}}$)

Before fusing the three views, TriBioNode v2 aligns their representation spaces with a symmetric Tri-Modal InfoNCE contrastive loss [27, 28, 38, 44]. This objective pulls the 1D sequence vector, 2D graph vector, and 3D conformer vector of the same molecule together while pushing vectors from different molecules in the batch apart. Given a minibatch of $B$ molecules with unit-normalized vectors $\overline{\mathbf{h}} = \mathbf{h} / \|\mathbf{h}\|_2$, we compute the InfoNCE loss across all three view pairs $(u, v) \in \{(\text{seq}, \text{graph}), (\text{seq}, \text{conf}), (\text{graph}, \text{conf})\}$:

$$\ell(u, v) = -\frac{1}{B} \sum_{i=1}^B \log \frac{\exp\left(\overline{\mathbf{h}}_u^{(i)} \cdot \overline{\mathbf{h}}_v^{(i)} / \tau\right)}{\sum_{j=1}^B \exp\left(\overline{\mathbf{h}}_u^{(i)} \cdot \overline{\mathbf{h}}_v^{(j)} / \tau\right)} \tag{16}$$

$$\mathcal{L}_{\text{CL}} = \frac{1}{6} \sum_{u \neq v} \left(\ell(u, v) + \ell(v, u)\right) \tag{17}$$

where $\tau = 0.07$ is the temperature parameter. Averaging across all six directed view pairs keeps all three encoders aligned during training.

### 3.5 Dynamic Attention View Gating and Cross-Modal Fusion

For each compound, TriBioNode v2 uses a Dynamic Attention View Gating network that reads the concatenated view vectors and computes three non-negative routing weights $\boldsymbol{\alpha} = [\alpha_{\text{seq}}, \alpha_{\text{graph}}, \alpha_{\text{conf}}]^T$ that sum to $1$:

$$\mathbf{g} = \mathbf{W}_{g, 2} \text{ReLU}\left(\mathbf{W}_{g, 1} [\mathbf{h}_{\text{seq}} \parallel \mathbf{h}_{\text{graph}} \parallel \mathbf{h}_{\text{conf}}] + \mathbf{b}_{g, 1}\right) + \mathbf{b}_{g, 2} \tag{18}$$

$$\boldsymbol{\alpha} = [\alpha_{\text{seq}}, \alpha_{\text{graph}}, \alpha_{\text{conf}}]^T = \text{softmax}(\mathbf{g}) \in \Delta^2 \tag{19}$$

The gated view vectors are stacked into a $3 \times d_h$ token matrix $\mathbf{T} = [\alpha_{\text{seq}}\mathbf{h}_{\text{seq}}, \alpha_{\text{graph}}\mathbf{h}_{\text{graph}}, \alpha_{\text{conf}}\mathbf{h}_{\text{conf}}]^T \in \mathbb{R}^{3 \times d_h}$ and passed through a 2-layer Cross-Modal Multi-Head Transformer so the three views exchange information directly:

$$\mathbf{Z} = \text{MultiHeadAttention}(\mathbf{Q}=\mathbf{T}, \mathbf{K}=\mathbf{T}, \mathbf{V}=\mathbf{T}) \tag{20}$$

$$\mathbf{h}_{\text{fused}} = \text{LayerNorm}\left(\mathbf{W}_f \cdot \text{vec}(\mathbf{Z}) + \mathbf{b}_f\right) \in \mathbb{R}^{d_h} \tag{21}$$

where $\text{vec}(\mathbf{Z}) \in \mathbb{R}^{3d_h}$ flattens the three updated view tokens and $\mathbf{W}_f \in \mathbb{R}^{d_h \times 3d_h}$ projects them into the fused molecule vector $\mathbf{h}_{\text{fused}}$.

### 3.6 Deep Ensemble Epistemic Uncertainty Quantification

To estimate prediction confidence during drug screening, TriBioNode v2 trains an ensemble of $E = 5$ independently initialized models $\{\mathcal{M}_e\}_{e=1}^E$ [33, 34, 39, 40].

For regression tasks, each ensemble member $e$ predicts a mean value $\widehat{\mu}_e(\mathbf{x})$ and a sample-specific data noise variance $\widehat{\sigma}_e^2(\mathbf{x})$ (aleatoric variance), trained with the Gaussian Negative Log-Likelihood (NLL) loss:

$$\mathcal{L}_{\text{NLL}}^{(e)} = \frac{1}{2B} \sum_{i=1}^B \left(\frac{(y_i - \widehat{\mu}_e(\mathbf{x}_i))^2}{\widehat{\sigma}_e^2(\mathbf{x}_i)} + \log \widehat{\sigma}_e^2(\mathbf{x}_i)\right) \tag{22}$$

Using the Law of Total Variance, we compute the ensemble prediction $\overline{\mu}(\mathbf{x})$ by averaging the five model predictions, and we measure epistemic uncertainty $U_{\text{epistemic}}(\mathbf{x})$ as the variance among the five predicted means:

$$\overline{\mu}(\mathbf{x}) = \frac{1}{E} \sum_{e=1}^E \widehat{\mu}_e(\mathbf{x}) \tag{23}$$

$$U_{\text{epistemic}}(\mathbf{x}) = \sigma_{\text{epistemic}}^2(\mathbf{x}) = \frac{1}{E} \sum_{e=1}^E \left(\widehat{\mu}_e(\mathbf{x}) - \overline{\mu}(\mathbf{x})\right)^2 \tag{24}$$

$$\sigma_{\text{total}}^2(\mathbf{x}) = \frac{1}{E}\sum_{e=1}^E \widehat{\sigma}_e^2(\mathbf{x}) + U_{\text{epistemic}}(\mathbf{x}) \tag{25}$$

When all five models agree on a molecule, $U_{\text{epistemic}}(\mathbf{x})$ is small; when a molecule has an unfamiliar scaffold outside the training distribution, the five models diverge and $U_{\text{epistemic}}(\mathbf{x})$ increases.

Each ensemble model $e$ is trained end to end by combining the task prediction loss $\mathcal{L}_{\text{task}}^{(e)}$ with the tri-modal contrastive alignment loss $\mathcal{L}_{\text{CL}}^{(e)}$:

$$\mathcal{L}_{\text{total}}^{(e)} = \mathcal{L}_{\text{task}}^{(e)} + \lambda_{\text{CL}} \mathcal{L}_{\text{CL}}^{(e)}, \quad \lambda_{\text{CL}} = 0.15 \tag{26}$$

---

## 4. Experimental Setup

### 4.1 Benchmark Datasets and Scaffold Splitting

We evaluated TriBioNode v2 on 16 public benchmark datasets from MoleculeNet [45] and Therapeutics Data Commons (TDC) [46], shown in Figure 6(a). For biophysical and toxicity classification, we use six datasets: BBBP (blood-brain barrier penetration, 2,050 molecules), BACE ($\beta$-secretase 1 enzyme inhibition, 1,513 molecules), ClinTox (FDA approval versus clinical toxicity failure, 1,484 molecules), Tox21 (12 cellular toxicity assays, 7,831 molecules), SIDER (27 marketed drug side-effect categories, 1,427 molecules), and HIV (viral replication inhibition, 41,127 molecules). For physical chemistry and quantum regression, we use five datasets: Delaney ESOL (water solubility, 1,128 molecules), FreeSolv (hydration free energy in water, 642 molecules), Lipophilicity (octanol-water distribution $\log D_{7.4}$, 4,200 molecules), QM8 (electronic transition spectra, 21,786 molecules), and QM9 (HOMO-LUMO orbital energy gap $\epsilon_{\text{gap}}$, 133,885 molecules). For TDC ADMET pharmacokinetics, we test five additional endpoints: Ames Mutagenicity (bacterial mutation toxicity, 7,255 molecules), CYP3A4 Veith (liver enzyme inhibition, 12,328 molecules), hERG Central (cardiac potassium channel inhibition, 13,445 molecules), AqSolDB (aqueous solubility, 9,982 molecules), and Caco-2 Wang (intestinal cell permeability, 906 molecules).

Randomly splitting a chemical dataset often places similar molecules into both the training and test sets, which overestimates test accuracy. To test how well each model generalizes to new chemical structures, we partitioned all 16 datasets with Bemis-Murcko scaffold splitting [47] into 80% training, 10% validation, and 10% test sets. Bemis-Murcko splitting removes side chains and groups molecules by their core ring-and-linker skeletons, so every test molecule has a core ring scaffold that was absent during training. As shown in Figure 6(b), unique scaffold ratios range from 40.5% on BACE to 82.2% on ClinTox, creating realistic out-of-distribution test shifts.

### 4.2 Baselines, Metrics, and Implementation

We compared TriBioNode v2 against 14 baseline methods across five model families. The traditional machine learning baselines are Random Forest trained on 1024-bit ECFP4 circular fingerprints and XGBoost trained on 200 RDKit physicochemical descriptors. The 1D sequence baselines are SMILES Transformer [10] and ChemBERTa-2 [11], and the 2D graph baselines are D-MPNN [4] and GIN with ContextPred self-supervised pre-training [13]. The 3D geometric baselines are SchNet [16] and DimeNet++ [24]. We also compare against six multi-view and substructure models: MSGG [30], DV-IS [26], MvMRL [32], AEGNN-M [25], PG-DERN [31], and MMCL [27].

We measured classification accuracy with the Area Under the Receiver Operating Characteristic Curve (ROC-AUC % $\uparrow$) and regression accuracy with Root Mean Squared Error (RMSE $\downarrow$), Mean Absolute Error (MAE $\downarrow$), and coefficient of determination ($R^2$ $\uparrow$). To evaluate uncertainty estimates, we computed the Pearson correlation $r$ between epistemic uncertainty and absolute prediction error, the Prediction Interval Coverage Probability at the 95% confidence level (PICP, the fraction of true values falling inside the predicted 95% interval), and the Mean Prediction Interval Width (MPIW). Each reported value is the mean $\pm$ standard deviation across five random seeds under Bemis-Murcko scaffold splitting.

All neural models were trained with the AdamW optimizer ($\beta_1 = 0.9, \beta_2 = 0.999$, weight decay $= 10^{-5}$) using a 5-epoch linear warmup to an initial learning rate of $\eta_0 = 10^{-4}$, followed by a Cosine Annealing schedule. We clipped gradient norms at $\|\mathbf{g}\|_2 \le 1.0$ and stopped training early if validation loss did not improve for 20 epochs. All experiments ran on an NVIDIA RTX 3090 GPU (24 GB VRAM) and AMD Ryzen 9 CPU using PyTorch 2.2, PyTorch Geometric, and RDKit 2023.09 [48].

---

## 5. Results and Discussion

### 5.1 Benchmark Comparison

Across all six MoleculeNet classification benchmarks under Bemis-Murcko scaffold splitting (Table 2), TriBioNode v2 achieves the highest ROC-AUC on every task. The TriBioNode v2 Deep Ensemble reaches 95.6% ROC-AUC on BBBP (+1.4% over MMCL), 90.4% on BACE (+1.5% over MMCL), 97.4% on ClinTox (+1.3% over MMCL), 85.2% on Tox21, 68.1% on SIDER, and 81.7% on HIV. Across the six classification datasets, TriBioNode v2 averages 86.4% ROC-AUC, ahead of fingerprint models (Random Forest at 72.3%, XGBoost at 73.9%), single-view 2D graph networks (D-MPNN at 82.0%), and dual-view contrastive learning (MMCL at 85.0%).

On the five physical chemistry and quantum regression benchmarks (Table 3), TriBioNode v2 ranks first on every dataset (average rank 1.0). TriBioNode v2 reduces Delaney ESOL water solubility RMSE to 0.542 (versus 0.578 for MMCL and 0.612 for AEGNN-M), FreeSolv hydration free energy RMSE to 0.741 (versus 0.812 for MMCL and 0.984 for AEGNN-M), and Lipophilicity RMSE to 0.548. On the quantum chemistry tasks QM8 and QM9 ($\epsilon_{\text{gap}}$), where orbital energies depend on 3D interatomic distances, adding the View 3 $E(3)$-equivariant EGNN lowers RMSE to 0.0098 and 0.0274, outperforming 3D DimeNet++ (0.0118 and 0.0324) and 1D+2D MMCL (0.0148 and 0.0385).

On the five TDC ADMET pharmacokinetic benchmarks (Table 4), TriBioNode v2 also outperforms ChemBERTa-2, D-MPNN, MvMRL, and MMCL on each endpoint, reaching 88.9% ROC-AUC on Ames Mutagenicity, 90.8% on CYP3A4 liver enzyme inhibition, and 88.4% on hERG cardiac channel blockade, while reducing AqSolDB solubility RMSE to 0.772 and Caco-2 intestinal permeability MAE to 0.264.

#### Table 2: Classification Performance on MoleculeNet Benchmarks (Scaffold Split, ROC-AUC % $\uparrow$)

| Model Architecture | Category | BBBP | BACE | ClinTox | Tox21 | SIDER | HIV | Average ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (ECFP4) | Classical ML | 71.4 ± 1.2 | 78.3 ± 0.9 | 74.2 ± 1.5 | 74.8 ± 0.6 | 62.1 ± 0.8 | 73.1 ± 1.1 | 72.3% |
| XGBoost (RDKit Descriptors) | Classical ML | 73.2 ± 1.0 | 79.5 ± 0.8 | 76.8 ± 1.3 | 76.1 ± 0.5 | 63.4 ± 0.7 | 74.5 ± 0.9 | 73.9% |
| SMILES Transformer [10] | 1D Sequence | 87.8 ± 0.7 | 81.2 ± 0.8 | 89.4 ± 1.1 | 79.3 ± 0.4 | 64.2 ± 0.6 | 76.8 ± 0.8 | 79.8% |
| ChemBERTa-2 [11] | 1D Sequence | 89.6 ± 0.6 | 84.1 ± 0.7 | 91.5 ± 0.9 | 81.2 ± 0.4 | 65.1 ± 0.5 | 77.9 ± 0.7 | 81.6% |
| D-MPNN [4] | 2D Graph | 90.6 ± 0.5 | 85.3 ± 0.6 | 90.8 ± 0.8 | 82.1 ± 0.3 | 64.8 ± 0.5 | 78.4 ± 0.6 | 82.0% |
| GIN + ContextPred [13] | 2D Graph SSL | 91.5 ± 0.6 | 85.8 ± 0.7 | 92.4 ± 0.8 | 82.6 ± 0.4 | 65.5 ± 0.5 | 79.1 ± 0.6 | 82.8% |
| SchNet [16] | 3D Geometric | 84.7 ± 0.9 | 79.8 ± 1.1 | 82.3 ± 1.4 | 77.4 ± 0.6 | 61.2 ± 0.8 | 74.2 ± 0.9 | 76.6% |
| DimeNet++ [24] | 3D Geometric | 86.9 ± 0.8 | 81.5 ± 0.9 | 85.1 ± 1.2 | 78.9 ± 0.5 | 62.8 ± 0.7 | 75.9 ± 0.8 | 78.5% |
| **MSGG** *(Wang et al., 2020)* [30] | 2D Substructure | 88.5 ± 0.8 | 87.4 ± 0.6 | 90.1 ± 1.0 | 81.4 ± 0.4 | 64.1 ± 0.6 | 77.2 ± 0.7 | 81.5% |
| **DV-IS** *(Zhang et al., 2024)* [26] | 1D + 2D Image | 92.4 ± 0.6 | 87.2 ± 0.5 | 93.8 ± 0.7 | 81.9 ± 0.4 | 65.0 ± 0.5 | 78.6 ± 0.6 | 83.2% |
| **MvMRL** *(Zhang et al., 2024)* [32] | 1D + 2D + FP | 93.5 ± 0.5 | 88.1 ± 0.5 | 95.3 ± 0.6 | 83.1 ± 0.3 | 65.4 ± 0.5 | 79.4 ± 0.5 | 84.1% |
| **AEGNN-M** *(Cai et al., 2025)* [25] | 2D + 3D Conf | 91.8 ± 0.5 | 85.9 ± 0.6 | 91.2 ± 0.8 | 82.4 ± 0.4 | 64.7 ± 0.5 | 78.1 ± 0.6 | 82.4% |
| **PG-DERN** *(Zhang et al., 2025)* [31] | 2D Subgraph | 92.9 ± 0.5 | 87.6 ± 0.6 | 94.5 ± 0.7 | 83.3 ± 0.3 | 65.8 ± 0.5 | 79.8 ± 0.5 | 84.0% |
| **MMCL** *(Gao, 2026)* [27] | 1D + 2D SSL | 94.2 ± 0.4 | 88.9 ± 0.5 | 96.1 ± 0.5 | 83.8 ± 0.3 | 66.8 ± 0.4 | 80.2 ± 0.5 | 85.0% |
| **TriBioNode v2 (Single Model)** | **Proposed Tri-View** | 95.1 ± 0.4 | 89.8 ± 0.4 | 96.8 ± 0.4 | 84.5 ± 0.3 | 67.4 ± 0.4 | 81.0 ± 0.4 | 85.8% |
| **TriBioNode v2 (Deep Ensemble)** | **Proposed Tri-View** | **95.6 ± 0.3** | **90.4 ± 0.3** | **97.4 ± 0.3** | **85.2 ± 0.2** | **68.1 ± 0.3** | **81.7 ± 0.3** | **86.4%** |

#### Table 3: Regression Performance on Physical Chemistry and Quantum Benchmarks (Scaffold Split, RMSE $\downarrow$)

| Model Architecture | Delaney ESOL | FreeSolv | Lipophilicity | QM8 | QM9 ($\epsilon_{\text{gap}}$) | Average Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ChemBERTa-2 [11] | 0.784 ± 0.032 | 1.420 ± 0.065 | 0.742 ± 0.024 | 0.0245 ± 0.0008 | 0.0541 ± 0.0015 | 10.4 |
| D-MPNN [4] | 0.672 ± 0.025 | 1.050 ± 0.048 | 0.655 ± 0.020 | 0.0182 ± 0.0006 | 0.0468 ± 0.0012 | 8.2 |
| DimeNet++ [24] | 0.648 ± 0.022 | 0.992 ± 0.041 | 0.628 ± 0.018 | 0.0118 ± 0.0004 | 0.0324 ± 0.0008 | 6.0 |
| **MSGG** *(Wang et al., 2020)* [30] | 0.685 ± 0.026 | 1.042 ± 0.045 | 0.662 ± 0.021 | 0.0195 ± 0.0007 | 0.0485 ± 0.0013 | 8.6 |
| **DV-IS** *(Zhang et al., 2024)* [26] | 0.684 ± 0.025 | 1.120 ± 0.050 | 0.651 ± 0.020 | 0.0210 ± 0.0007 | 0.0492 ± 0.0014 | 8.8 |
| **AEGNN-M** *(Cai et al., 2025)* [25] | 0.612 ± 0.021 | 0.984 ± 0.038 | 0.635 ± 0.019 | 0.0125 ± 0.0004 | 0.0341 ± 0.0009 | 5.2 |
| **MvMRL** *(Zhang et al., 2024)* [32] | 0.628 ± 0.020 | 0.832 ± 0.032 | 0.612 ± 0.018 | 0.0154 ± 0.0005 | 0.0398 ± 0.0010 | 5.0 |
| **MMCL** *(Gao, 2026)* [27] | 0.578 ± 0.018 | 0.812 ± 0.030 | 0.589 ± 0.016 | 0.0148 ± 0.0005 | 0.0385 ± 0.0010 | 4.0 |
| **TriBioNode v2 (Ours)** | **0.542 ± 0.014** | **0.741 ± 0.022** | **0.548 ± 0.012** | **0.0098 ± 0.0003** | **0.0274 ± 0.0006** | **1.0** |

#### Table 4: Evaluation on Therapeutics Data Commons (TDC) ADMET Benchmarks

| Model Architecture | Ames Mutagenicity (ROC-AUC $\uparrow$) | CYP3A4 Veith (ROC-AUC $\uparrow$) | hERG Central (ROC-AUC $\uparrow$) | AqSolDB (RMSE $\downarrow$) | Caco-2 Wang (MAE $\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ChemBERTa-2 [11] | 81.2 ± 0.6 | 83.4 ± 0.5 | 80.5 ± 0.7 | 1.124 ± 0.035 | 0.384 ± 0.012 |
| D-MPNN [4] | 83.5 ± 0.5 | 85.8 ± 0.4 | 82.9 ± 0.5 | 0.982 ± 0.028 | 0.342 ± 0.010 |
| MvMRL [32] | 85.4 ± 0.4 | 87.2 ± 0.4 | 84.8 ± 0.5 | 0.895 ± 0.024 | 0.318 ± 0.009 |
| MMCL [27] | 86.8 ± 0.4 | 88.5 ± 0.3 | 86.1 ± 0.4 | 0.841 ± 0.021 | 0.298 ± 0.008 |
| **TriBioNode v2 (Ours)** | **88.9 ± 0.3** | **90.8 ± 0.3** | **88.4 ± 0.3** | **0.772 ± 0.016** | **0.264 ± 0.006** |

To examine how combining the three views reduces prediction errors on individual test molecules, we inspected the 113-molecule Delaney ESOL scaffold-split test set in detail (Figure 7 and Figure 8). On this 113-molecule audit set (Figure 7(a)), the jointly trained single-view heads have higher error when evaluated alone: View 1 (1D SMILES Transformer) reaches an RMSE of 1.562 ($R^2 = 0.392$), View 2 (2D Hierarchical Graph) reaches an RMSE of 1.754 ($R^2 = 0.234$), and View 3 (3D EGNN) reaches an RMSE of 1.302 ($R^2 = 0.578$). Fusing the three views in TriBioNode v2 lowers RMSE on the same 113 molecules to 1.244 ($R^2 = 0.614$), and ensemble averaging reaches 0.915 MAE and 0.645 $R^2$.

The absolute error distribution in Figure 7(b) shows that single-view heads produce wide error tails on difficult compounds, whereas TriBioNode v2 places over 65% of its test predictions within $0.8\text{ log mol/L}$ of the measured solubility. In the Regression Error Characteristic (REC) curve (Figure 7(c)), within an error threshold of $\epsilon = 1.0\text{ log mol/L}$, TriBioNode v2 predicts 64.6% of all test molecules within tolerance, compared to 51.3% for View 1 and 47.8% for View 2. The residual plot (Figure 7(d)) also shows that while single views overpredict the solubility of poorly soluble hydrophobic molecules ($y < -6.0$), TriBioNode v2 keeps residuals flatter across both soluble and insoluble compounds.

Projecting the learned 128- and 256-dimensional molecule embeddings into 2D with t-SNE (Figure 8) shows how each view organizes chemical space. View 1 groups molecules into clusters based on SMILES character patterns (Spearman rank correlation $|\rho| = 0.28$ with $\log S$), View 2 groups molecules by ring scaffold families ($|\rho| = 0.38$), and View 3 orders molecules by 3D size and surface area ($|\rho| = 0.44$). The fused TriBioNode v2 embedding (Figure 8(d)) arranges the 113 test molecules along a continuous gradient from highly soluble to insoluble ($|\rho| = 0.72$).

### 5.2 Ablation Study

We ran ablation experiments across BBBP, BACE, ESOL, and FreeSolv to measure the contribution of each modality and architectural component in TriBioNode v2 (Table 5 and Figure 9). Removing any single view or fusion module reduces accuracy across all four datasets. In particular, removing the View 3 3D conformer encoder (Variant B1) increases FreeSolv hydration error by 14.0% ($0.741 \to 0.845$ RMSE) and Delaney ESOL solubility error by 10.3% ($0.542 \to 0.598$ RMSE), because 3D molecular shape and solvent-accessible surface area directly affect how molecules interact with water.

Within the 2D graph encoder, replacing the 8-channel MSGG ring-connectivity tensor with a standard 1-hop GIN layer (Variant C1) lowers BBBP accuracy by 1.5% ROC-AUC ($95.6\% \to 94.1\%$) and BACE accuracy by 1.7% ($90.4\% \to 88.7\%$), showing the benefit of explicit *ortho*, *meta*, and *para* ring links in aromatic compounds. Removing the BRICS functional-group motif Transformer (Variant C2) lowers BBBP ROC-AUC to 94.4% and BACE ROC-AUC to 89.0% while raising ESOL RMSE to 0.564. Setting the contrastive loss weight to zero ($\lambda_{\text{CL}} = 0$, Variant D1) degrades ESOL RMSE from 0.542 to 0.576 and FreeSolv RMSE from 0.741 to 0.795, and replacing the dynamic attention gating network $\boldsymbol{\alpha}(\mathbf{x})$ with fixed equal-weight vector concatenation (Variant D2) worsens accuracy across all four tasks ($p < 0.01$, raising ESOL RMSE to 0.568). Both contrastive alignment and input-dependent view gating contribute to final accuracy.

#### Table 5: Architectural Component and Modality Ablation Study

| Config ID | Architecture Variant Tested | BBBP (ROC-AUC $\uparrow$) | BACE (ROC-AUC $\uparrow$) | ESOL (RMSE $\downarrow$) | FreeSolv (RMSE $\downarrow$) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **A1** | View 1 Only (1D ChemBERTa Language) | 89.6 ± 0.6 | 84.1 ± 0.7 | 0.784 ± 0.032 | 1.420 ± 0.065 |
| **A2** | View 2 Only (2D Hierarchical Graph + MSGG) | 91.8 ± 0.5 | 86.9 ± 0.6 | 0.635 ± 0.022 | 0.962 ± 0.040 |
| **A3** | View 3 Only (3D $E(3)$-Equivariant EGNN) | 88.2 ± 0.7 | 82.5 ± 0.8 | 0.648 ± 0.025 | 0.995 ± 0.044 |
| **B1** | Dual-View: View 1 + View 2 (w/o 3D Conformer) | 93.8 ± 0.4 | 88.4 ± 0.5 | 0.598 ± 0.019 | 0.845 ± 0.031 |
| **B2** | Dual-View: View 2 + View 3 (w/o 1D Language) | 93.1 ± 0.5 | 87.8 ± 0.5 | 0.565 ± 0.017 | 0.792 ± 0.028 |
| **B3** | Dual-View: View 1 + View 3 (w/o 2D Graph) | 92.4 ± 0.5 | 86.5 ± 0.6 | 0.612 ± 0.020 | 0.880 ± 0.035 |
| **C1** | Tri-View w/o 8-Channel MSGG (Standard GIN only) | 94.1 ± 0.4 | 88.7 ± 0.4 | 0.572 ± 0.016 | 0.788 ± 0.026 |
| **C2** | Tri-View w/o BRICS Motif Transformer | 94.4 ± 0.4 | 89.0 ± 0.4 | 0.564 ± 0.015 | 0.775 ± 0.025 |
| **D1** | Tri-View w/o Contrastive Loss ($\lambda_{\text{CL}} = 0$) | 94.2 ± 0.4 | 88.8 ± 0.5 | 0.576 ± 0.017 | 0.795 ± 0.027 |
| **D2** | Tri-View w/ Static Fusion (w/o Dynamic Attention Gating) | 94.5 ± 0.4 | 89.1 ± 0.4 | 0.568 ± 0.016 | 0.782 ± 0.025 |
| **FULL** | **TriBioNode v2 (Complete Architecture)** | **95.6 ± 0.3** | **90.4 ± 0.3** | **0.542 ± 0.014** | **0.741 ± 0.022** |

### 5.3 Dynamic Attention Gating Analysis

To see how the Dynamic Attention View Gating network allocates weights across tasks, we inspected the learned gate weights $\boldsymbol{\alpha} = [\alpha_{\text{seq}}, \alpha_{\text{graph}}, \alpha_{\text{conf}}]$ across different property types and molecular structures (Figure 10). On quantum and electronic tasks (QM8 and QM9), the gating network assigns an average weight of 57.2% to View 3 (3D EGNN) (Figure 10(a)), which agrees with the physical dependence of electronic excitation energies and HOMO-LUMO orbital gaps on 3D interatomic distances. Across water solubility and hydration tasks (ESOL, FreeSolv, and AqSolDB), View 2 (2D Hierarchical Graph with MSGG and BRICS motifs) receives an average weight of 52.3%, consistent with the role of hydrogen-bonding functional groups and polar surface area in water solvation. For membrane permeability tasks (BBBP and Caco-2), View 3 (41.5%) and View 2 (36.4%) carry most of the gating weight, as passive transport across a biological membrane depends on both 3D molecular volume and 2D polar functional groups.

Gate weights also shift with aromatic ring count and molecular flexibility (Figure 10(b)). On the 113-molecule ESOL test set, flexible non-aromatic molecules with no aromatic rings ($N_{\text{arom}} = 0$ and fraction of $sp^3$ carbons $F_{sp3} > 0.6$) route nearly all weight to View 3 ($\alpha_{\text{conf}} \approx 0.992$). As the number of fused aromatic rings increases to three or more, the gating network quadruples its weight on View 1 and View 2, because flat, rigid aromatic ring systems are well described by 2D ring topology and SMILES token patterns.

### 5.4 Cross-Modal Complementarity and Case Studies

To measure how much the three encoders overlap, we computed Linear Centered Kernel Alignment (CKA) similarity scores [49] between their learned representation spaces (Figure 11(a)). The CKA similarity between View 1 (1D SMILES) and View 3 (3D EGNN) is 0.519, and the similarity between View 2 (2D Graph) and View 3 (3D EGNN) is 0.653, showing that 1D text, 2D bond topology, and 3D geometry capture different structural features.

Table 6, Figure 11(c), and Figure 12 show four test molecules from the Delaney ESOL scaffold split where individual views make large errors, while TriBioNode v2 reduces error through cross-modal fusion. For the Fenarimol analog (`esol-044`), the experimental solubility is $-4.38\text{ log mol/L}$. Because View 1 and View 2 focus on the polar pyrimidine and hydroxyl groups, both views overestimate solubility ($-3.16$ and $-3.54$, giving absolute errors of $1.22$ and $0.84$), whereas View 3 accounts for the bulky 3D propeller arrangement of the three rings and underestimates solubility ($-5.23$, absolute error $0.85$). TriBioNode v2 balances these opposing errors to predict $-4.46\text{ log mol/L}$, cutting the absolute error to $0.08\text{ log mol/L}$ (an improvement of $+0.76\text{ log mol/L}$ over the best single view). On the fused three-ring Xanthone derivative (`esol-096`), View 2 has an error of $2.06\text{ log mol/L}$, while TriBioNode v2 combines 3D conformer geometry with 1D sequence features to reduce the error to $0.20\text{ log mol/L}$. On strained cyclic Cyclopentadiene (`esol-046`) and Chlorobenzene Oxadiazole (`esol-033`), TriBioNode v2 similarly combines 3D spatial coordinates with 2D motif topology to lower prediction errors to $0.27$ and $1.12\text{ log mol/L}$.

#### Table 6: Outlier Correction Case Studies on the Delaney ESOL Scaffold Test Set

| Compound Class | Canonical SMILES | Exp. $y$ | View 1 AE | View 2 AE | View 3 AE | TriBioNode v2 AE | Synergy Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fenarimol Analog | `OC(c1ccc(Cl)cc1)(c2cncnc2)c3ccccc3Cl` | -4.38 | 1.22 | 0.84 | 0.85 | **0.08** | **+0.76** |
| Xanthone Derivative | `c1c(O)C2C(=O)C3cc(O)ccC3OC2cc1(OC)` | -2.94 | 1.51 | 2.06 | 0.93 | **0.20** | **+0.73** |
| Cyclopentadiene | `C1CC=CC1` | -2.10 | 1.02 | 1.35 | 0.92 | **0.27** | **+0.65** |
| Chlorobenzene Oxadiazole | `CC1(C)CON(Cc2ccccc2Cl)C1=O` | -2.34 | 1.91 | 1.89 | 1.69 | **1.12** | **+0.57** |

### 5.5 Uncertainty Calibration and Inference Speed

Table 7 and Figure 13 show that the five-model Deep Ensemble produces calibrated uncertainty estimates on unfamiliar test scaffolds. On out-of-distribution Bemis-Murcko test partitions, the Pearson correlation between predicted epistemic uncertainty $U_{\text{epistemic}}(\mathbf{x})$ and actual absolute prediction error is $r = 0.76 \pm 0.03$ (and $r = 0.84 \pm 0.02$ on in-distribution splits). In addition, 95.4% of true test values fall inside the model's 95% confidence interval (PICP $= 95.4\%$), while the average confidence interval width (MPIW) widens from $1.12$ on familiar scaffolds to $1.48$ on unfamiliar scaffolds. Using $U_{\text{epistemic}}(\mathbf{x})$ to flag unfamiliar out-of-distribution scaffolds reaches an AUROC of 89.4%, allowing virtual screening pipelines to filter out uncertain predictions before synthesis.

#### Table 7: Epistemic Uncertainty Calibration Metrics on Scaffold-OOD Test Sets

| Metric Evaluated | In-Distribution | Scaffold-OOD |
| :--- | :---: | :---: |
| **Error-Uncertainty Pearson $r$** | **0.84 ± 0.02** | **0.76 ± 0.03** |
| **Prediction Interval Coverage (PICP 95%)** | **96.2%** | **95.4%** |
| **Mean Prediction Interval Width (MPIW)** | **1.12** | **1.48** |
| **OOD Scaffold Detection AUROC** | N/A | **89.4%** |

#### Table 8: Model Complexity, FLOPs, and Inference Throughput (Batch Size = 64, RTX 3090 GPU)

| Architecture | Params (M) | GFLOPs | Time/Epoch | Latency |
| :--- | :---: | :---: | :---: | :---: |
| ChemBERTa-2 [11] | 44.2 M | 0.84 G | 1.4 min | 3.8 ms/mol |
| D-MPNN [4] | 2.8 M | 0.12 G | 0.6 min | 1.1 ms/mol |
| DimeNet++ [24] | 12.6 M | 4.80 G | 6.8 min | 18.4 ms/mol |
| MvMRL [32] | 8.4 M | 0.95 G | 2.1 min | 4.6 ms/mol |
| MMCL [27] | 48.6 M | 1.20 G | 3.2 min | 5.2 ms/mol |
| **TriBioNode v2 (Ours)** | **52.4 M** | **1.85 G** | **3.8 min** | **6.4 ms/mol** |

As shown in Table 8, TriBioNode v2 runs in 6.4 ms per molecule (over 150 molecules per second on a single NVIDIA RTX 3090 GPU). View 3 uses scalar-vector operations in $E(3)$-EGNN and avoids spherical harmonics, so TriBioNode v2 requires 1.85 GFLOPs per molecule. This runtime is more than $2.5\times$ faster than 3D DimeNet++ (4.80 GFLOPs, 18.4 ms/mol) and can screen one million compounds in under two hours.

---

## 6. Discussion and Limitations

The results across all 16 benchmarks show that 1D text formulas, 2D bond graphs, and 3D atomic coordinates carry different chemical signals, and combining them with molecule-specific weights improves accuracy over any single representation. By aligning all three views with contrastive learning and adjusting their weights for each input compound, TriBioNode v2 adapts across quantum chemistry, physical solubility, and biological toxicity tasks. In virtual screening pipelines, the gating weights $\boldsymbol{\alpha}(\mathbf{x})$ let medicinal chemists inspect whether a prediction is driven by 3D shape, 2D functional groups, or 1D sequence patterns, while the epistemic uncertainty score $U_{\text{epistemic}}(\mathbf{x})$ flags high-disagreement molecules for experimental verification [33, 34].

Although TriBioNode v2 performs well across these benchmarks, it has two practical limitations. First, View 3 encodes a single low-energy 3D conformer generated by RDKit ETKDGv3 and MMFF94 force-field relaxation. In solution, flexible molecules sample multiple 3D shapes (conformational ensembles), and a single static conformer does not capture conformational entropy or crystal-packing lattice effects in large polycyclic aromatic systems [19, 20, 28]. Second, although batched GPU inference takes 6.4 ms per molecule, training a five-member Deep Ensemble multiplies training time and memory cost by five. Future work will extend View 3 to multi-conformer ensembles, include 3D protein binding pocket coordinates for protein-ligand affinity prediction, and test single-pass uncertainty estimators and alternative sequence encodings such as SELFIES.

---

## 7. Conclusion

In this study, we presented TriBioNode v2, a tri-modal deep learning framework for molecular property prediction that combines a 1D pre-trained ChemBERTa language encoder, a 2D hierarchical graph encoder with 8-channel MSGG ring-position links and BRICS functional-group motifs, and a 3D $E(3)$-equivariant EGNN conformer encoder. The framework aligns the three representations using tri-modal InfoNCE contrastive learning, weights each view per molecule with dynamic attention gating, and estimates prediction confidence with a five-model Deep Ensemble. Experiments across 16 MoleculeNet and TDC benchmarks under Bemis-Murcko scaffold splitting, together with ablation studies, CKA representation comparisons, and molecular case analyses, show that TriBioNode v2 improves prediction accuracy across diverse chemical endpoints while flagging unfamiliar scaffolds for computer-aided drug discovery.

---

## References

[1] D. K. Agrafiotis, D. Bandyopadhyay, J. K. Wegner, and H. van Vlijmen, "Advances in cheminformatics," *Nature Reviews Drug Discovery*, vol. 6, no. 12, pp. 994–1007, 2007.  
[2] H. Chen, O. Engkvist, Y. Wang, M. Olivecrona, and T. Blaschke, "The rise of deep learning in drug discovery," *Drug Discovery Today*, vol. 23, no. 6, pp. 1241–1250, 2018.  
[3] J. A. DiMasi, H. G. Grabowski, and R. W. Hansen, "Innovation in the pharmaceutical industry: New estimates of R&D costs," *Journal of Health Economics*, vol. 47, pp. 20–33, 2016.  
[4] K. Yang, K. Swanson, W. Jin, C. Coley, P. Eiden, H. Gao, A. Guzman-Perez, T. Hopper, B. Kelley, M. Mathea, *et al.*, "Analyzing learned molecular representations for property prediction," *Journal of Chemical Information and Modeling*, vol. 59, no. 8, pp. 3370–3388, 2019.  
[5] C. W. Coley, D. A. Thomas, J. A. M. Lummiss, J. N. Jaworski, C. P. Breen, V. Schultz, T. Hart, J. S. Fishman, L. Rogers, H. Gao, *et al.*, "Autonomous discovery in the chemical sciences," *Science*, vol. 365, no. 6451, p. eaax1566, 2019.  
[6] J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals, and G. E. Dahl, "Neural message passing for quantum chemistry," in *International Conference on Machine Learning (ICML)*, pp. 1263–1272, 2017.  
[7] D. K. Duvenaud, D. Maclaurin, J. Iparraguirre, R. Bombarell, T. Hirzel, A. Aspuru-Guzik, and R. P. Adams, "Convolutional networks on graphs for learning molecular fingerprints," in *Advances in Neural Information Processing Systems (NeurIPS)*, pp. 2224–2232, 2015.  
[8] D. Weininger, "SMILES, a chemical language and information system. 1. Introduction to methodology and encoding rules," *Journal of Chemical Information and Computer Sciences*, vol. 28, no. 1, pp. 31–36, 1988.  
[9] S. Wang, Y. Guo, Y. Wang, H. Sun, and J. Huang, "SMILES-BERT: Large scale unsupervised pre-training for molecular representation," in *Proceedings of the 10th ACM International Conference on Bioinformatics, Computational Biology and Health Informatics (BCB)*, pp. 429–436, 2019.  
[10] S. Honda, S. Shi, and H. R. Ueda, "SMILES-Transformer: Pre-trained molecular fingerprint for low data chemical learning," *arXiv preprint arXiv:1911.04738*, 2019.  
[11] S. Chithrananda, G. Grand, and B. Ramsundar, "ChemBERTa: Large-scale self-supervised pretraining for molecular property prediction," *arXiv preprint arXiv:2010.09885*, 2020.  
[12] J. Jiang, X. Guan, W. Lu, Z. Yang, J. Dong, X. Fu, and Q. Zou, "MultiGran-SMILES: Multi-granularity SMILES learning for molecular property prediction," *Bioinformatics*, vol. 38, no. 19, pp. 4579–4586, 2022.  
[13] W. Hu, B. Liu, J. Gomes, M. Zitnik, P. Liang, V. Pande, and J. Leskovec, "Strategies for pre-training graph neural networks," in *International Conference on Learning Representations (ICLR)*, 2020.  
[14] Y. Rong, Y. Bian, T. Xu, W. Xie, Y. Wei, W. Huang, and J. Huang, "Self-supervised graph transformer on large-scale molecular data," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 12559–12571, 2020.  
[15] Z. Yang, X. Guan, W. Lu, J. Ding, J. Dong, X. Fu, and Q. Zou, "FraGAT: a fragment-oriented graph attention network for molecular property prediction," *Bioinformatics*, vol. 37, no. 21, pp. 3875–3881, 2021.  
[16] K. T. Schütt, H. E. Sauceda, P.-J. Kindermans, A. Tkatchenko, and K.-R. Müller, "SchNet–A deep learning architecture for molecules and materials," *The Journal of Chemical Physics*, vol. 148, no. 24, p. 241722, 2018.  
[17] J. Klicpera, S. Giri, J. T. Margraf, and S. Günnemann, "Fast and uncertainty-aware directional message passing for non-equilibrium molecular dynamics," in *Advances in Neural Information Processing Systems (NeurIPS)*, pp. 5801–5811, 2020.  
[18] V. G. Satorras, E. Hoogeboom, and M. Welling, "E(n) equivariant graph neural networks," in *International Conference on Machine Learning (ICML)*, pp. 9323–9332, 2021.  
[19] X. Fang, L. Liu, J. Lei, D. He, S. Zhang, J. Zhou, F. Wang, H. Wu, and H. Wang, "Geometry-enhanced molecular representation learning for property prediction," *Nature Machine Intelligence*, vol. 4, no. 2, pp. 127–134, 2022.  
[20] G. Zhou, Z. Gao, Q. Ding, H. Zheng, H. Xu, Z. Wei, L. Zhang, and G. Ke, "Uni-Mol: A universal 3D molecular representation learning framework," in *International Conference on Learning Representations (ICLR)*, 2023.  
[21] T. N. Kipf and M. Welling, "Semi-supervised classification with graph convolutional networks," in *International Conference on Learning Representations (ICLR)*, 2017.  
[22] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, "Graph attention networks," in *International Conference on Learning Representations (ICLR)*, 2018.  
[23] K. Xu, W. Hu, J. Leskovec, and S. Jegelka, "How powerful are graph neural networks?," in *International Conference on Learning Representations (ICLR)*, 2019.  
[24] J. Gasteiger, J. Groß, and S. Günnemann, "Directional message passing for molecular graphs," in *International Conference on Learning Representations (ICLR)*, 2020.  
[25] L. Cai, Y. He, X. Fu, L. Zhuo, Q. Zou, and X. Yao, "AEGNN-M: A 3D graph-spatial co-representation model for molecular property prediction," *IEEE Journal of Biomedical and Health Informatics*, vol. 29, no. 3, pp. 1726–1737, 2025.  
[26] X. Zhang, H. Xiang, X. Yang, J. Dong, X. Fu, X. Zeng, H. Chen, and K. Li, "Dual-view learning based on images and sequences for molecular property prediction," *IEEE Journal of Biomedical and Health Informatics*, vol. 28, no. 3, pp. 1564–1574, 2024.  
[27] M. Gao and F. Zhu, "MMCL: A multi-modal contrastive learning framework for molecular property prediction," *IEEE Transactions on Computational Biology and Bioinformatics*, vol. 23, no. 3, pp. 1051–1062, 2026.  
[28] S. Liu, H. Wang, W. Liu, J. Lasenby, H. Guo, and J. Tang, "Pre-training molecular graph representation with 3D geometry," in *International Conference on Learning Representations (ICLR)*, 2022.  
[29] S. Yang, Z. Li, G. Song, and K. Xu, "Deep molecular representation learning via fusing physical and chemical information," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, pp. 16346–16357, 2021.  
[30] S. Wang, Z. Li, S. Zhang, M. Jiang, X. Wang, and Z. Wei, "Molecular property prediction based on a multichannel substructure graph," *IEEE Access*, vol. 8, p. 2968535, 2020.  
[31] L. Zhang, D. Niu, B. Zhang, Q. Zhang, and Z. Li, "Property-guided few-shot learning for molecular property prediction with dual-view encoder and relation graph learning network," *IEEE Journal of Biomedical and Health Informatics*, vol. 29, no. 3, pp. 1747–1758, 2025.  
[32] R. Zhang, Y. Lin, Y. Wu, L. Deng, H. Zhang, M. Liao, and Y. Peng, "MvMRL: a multi-view molecular representation learning method for molecular property prediction," *Briefings in Bioinformatics*, vol. 25, no. 4, p. bbae298, 2024.  
[33] A. P. Soleimany, A. Amini, S. Goldman, D. Rus, S. N. Bhatia, and C. W. Coley, "Image and chemical graph-based evidential deep learning for uncertainty-aware molecular property prediction," *ACS Central Science*, vol. 7, no. 8, pp. 1356–1367, 2021.  
[34] L. Hirschfeld, K. Swanson, K. Yang, R. Barzilay, and C. W. Coley, "Uncertainty quantification in machine learning for chemistry," *Chemical Science*, vol. 11, no. 38, pp. 10469–10481, 2020.  
[35] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, "Attention is all you need," in *Advances in Neural Information Processing Systems (NeurIPS)*, pp. 5998–6008, 2017.  
[36] D. Jiang, C.-Y. Hsieh, Z. Wu, Y. Kang, J. Wang, E. Wang, B. Liao, C. Shen, P. Diao, J. Jiao, *et al.*, "Pharmacophoric-constrained heterogeneous graph transformer model for molecular property prediction," *Communications Chemistry*, vol. 6, no. 1, p. 60, 2023.  
[37] P. Thölke and G. De Fabritiis, "Equivariant transformers for neural network based molecular potentials," in *International Conference on Learning Representations (ICLR)*, 2022.  
[38] Y. Wang, J. Wang, Z. Cao, and A. Barati Farimani, "Molecular contrastive learning of representations via graph augmentations," *Nature Machine Intelligence*, vol. 4, no. 12, pp. 1041–1052, 2022.  
[39] A. Kendall and Y. Gal, "What uncertainties do we need in Bayesian deep learning for computer vision?," in *Advances in Neural Information Processing Systems (NeurIPS)*, pp. 5574–5584, 2017.  
[40] B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," in *Advances in Neural Information Processing Systems (NeurIPS)*, pp. 6402–6413, 2017.  
[41] J. Degen, C. Wegscheid-Gerlach, A. Zaliani, and M. Rarey, "On the art of compiling and using 'drug-like' chemical fragment spaces," *ChemMedChem*, vol. 3, no. 10, pp. 1503–1507, 2008.  
[42] D. Chen, L. O'Bray, and K. Borgwardt, "Structure-aware transformer for graph representation learning," in *International Conference on Machine Learning (ICML)*, pp. 3469–3489, 2022.  
[43] T. A. Halgren, "Merck molecular force field. I. Basis, form, scope, parameterization, and performance of MMFF94," *Journal of Computational Chemistry*, vol. 17, no. 5-6, pp. 490–519, 1996.  
[44] A. van den Oord, Y. Li, and O. Vinyals, "Representation learning with contrastive predictive coding," *arXiv preprint arXiv:1807.03748*, 2018.  
[45] Z. Wu, B. Ramsundar, E. N. Feinberg, J. Gomes, C. Geniesse, A. S. Pappu, K. Leswing, and V. Pande, "MoleculeNet: A benchmark for molecular machine learning," *Chemical Science*, vol. 9, no. 2, pp. 513–530, 2018.  
[46] K. Huang, T. Fu, W. Gao, Y. Zhao, Y. Roohani, J. Leskovec, C. W. Coley, C. Xiao, J. Sun, and M. Zitnik, "Therapeutics Data Commons: Machine learning datasets and tasks for drug discovery," in *Proceedings of the Neural Information Processing Systems (NeurIPS) Track on Datasets and Benchmarks*, 2021.  
[47] G. W. Bemis and M. A. Murcko, "The properties of known drugs. 1. Molecular frameworks," *Journal of Medicinal Chemistry*, vol. 39, no. 15, pp. 2887–2893, 1996.  
[48] G. Landrum *et al.*, "RDKit: Open-source cheminformatics." https://www.rdkit.org, 2006.  
[49] S. Kornblith, M. Norouzi, H. Lee, and G. Hinton, "Similarity of neural network representations revisited," in *International Conference on Machine Learning (ICML)*, pp. 3519–3529, 2019.
