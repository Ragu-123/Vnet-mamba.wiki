
# Wiki: Vesuvius Challenge - Surface Detection (VNet-Mamba)

## 1. Project Overview & Motivation
The **Vesuvius Challenge - Surface Detection** is a global machine learning competition to virtually unwrap the ancient Herculaneum scrolls. These scrolls were carbonized by the eruption of Mount Vesuvius in AD 79, fusing the papyrus layers together into solid charcoal blocks.

### The Challenge: "Virtual Unwrapping"
Physical unwrapping is impossible without destroying the artifacts. Instead, we use high-resolution 3D X-ray CT scans. The primary task is **3D Surface Segmentation**: identifying the exact voxels corresponding to the papyrus sheet within the volumetric scan.

This is exceptionally difficult due to:
* **Low Contrast:** Carbonized ink and papyrus have nearly identical densities.
* **Complex Geometry:** The scrolls are crushed, twisted, and folded.
* **Topological Constraints:** The output must be a single, continuous sheet. Spurious holes ("tears") or connections between layers ("wormholes") break the unwrapping software.

### The Solution: VNet-Mamba
This project introduces **VNet-Mamba**, a hybrid architecture that combines the spatial precision of a V-Net (Volumetric UNet) with the long-range sequential modeling of **Mamba (State Space Models)**. By treating the scroll's Z-axis (depth) as a sequence, Mamba allows the network to "track" layers through the volume, preventing the common error of merging adjacent sheets.

---

## 2. Methodology: Data Preprocessing
Standard binary masks are insufficient for this task. We employ a **Physics-Aware Preprocessing Pipeline** to generate rich, multi-channel training targets.

### 2.1. Input Normalization
* **Raw Data:** 16-bit unsigned integer CT volumes.
* **Preprocessing:** Converted to `float32` and normalized to the range $[0, 1]$. This preserves subtle density variations that are lost in standard 8-bit quantization.

### 2.2. The 6-Channel Target Tensor
Instead of training on a single binary mask, the model is supervised on 6 distinct channels to force it to learn the sheet's geometry and orientation:

| Channel | Component | Description |
| :--- | :--- | :--- |
| **0** | **Binary Mask** | The ground truth surface (0=Background, 1=Ink, 2=Ignore). |
| **1** | **Skeleton** | A 1-pixel wide topological skeleton generated via Lee's Algorithm (3D) or Zhang's Algorithm (2D). This represents the "core" connectivity of the sheet. |
| **2** | **Centerline** | A distance-transform gradient map (normalized $[0,1]$) indicating proximity to the sheet center. |
| **3** | **Vector Z ($dz$)** | The Z-component of the surface normal vector. |
| **4** | **Vector Y ($dy$)** | The Y-component of the surface normal vector. |
| **5** | **Vector X ($dx$)** | The X-component of the surface normal vector. |

*Code Reference: `precomputation.py` - `generate_centerline_and_vectors`*

---

## 3. Architecture: Mamba-Enhanced VNet-FPN

<img width="1024" height="559" alt="image" src="https://github.com/user-attachments/assets/1ecd0fc5-0fe4-4622-a828-81143c60907e" />

The model architecture is a custom variant of V-Net, specifically engineered for anisotropic volumetric data.

### 3.1. Physics Adapter (Input Block)
Before entering the neural network, the raw CT volume is processed by a `CalibratedPhysicsAdapter`.
* **Operation:** Computes explicit **Gradients** ($\nabla$) and **Laplacian** ($\Delta$) of the input volume.
* **Activation:** Features are passed through a `Tanh` activation.
* **Why?** This mimics "hand-crafted features" (edge detection) and forces the network to focus on texture changes immediately, rather than learning edge filters from scratch.

### 3.2. Hybrid Encoder (Mamba Integration)
The encoder follows a 3-stage downsampling path.
* **Factored Convolutions:** Instead of expensive $3\times3\times3$ convolutions, we use factored kernels: $(1,3,3)$ for spatial texture and $(3,1,1)$ for depth transitions. This respects the anisotropic nature of the data.
* **Mamba Z-Block:** In the deeper stages (Encoder 2 & 3), we insert **Bidirectional Mamba SSM** blocks.
    * **Mechanism:** Mamba models the Z-axis as a time-series sequence.
    * **Benefit:** It learns the repeating pattern of *Sheet $\to$ Gap $\to$ Sheet*.
    * **Complexity:** $O(D)$ linear complexity, allowing for deep context without the $O(D^2)$ memory cost of Transformers.

### 3.3. Deep Bottleneck
The bottleneck connects the encoder and decoder using:
1.  **ASPP (Atrous Spatial Pyramid Pooling):** Captures multi-scale spatial context using dilated convolutions.
2.  **Mamba Block:** Ensures global consistency across the entire Z-depth of the patch.

### 3.4. Topology Refinement Head
A novel output module designed to fix topological errors.
* **Input:** The raw logits from the decoder.
* **Operation:** Applies parallel branches of **Dilated Convolutions** (rates $r=1, 2, 4$).
* **Function:** Acts as a "learnable morphological closing" operator, filling in small holes and smoothing the surface boundaries before the final prediction.

---

## 4. Training Strategy: Topology-Focused Loss
We utilize a composite loss function (`FinalTopoLoss`) meticulously weighted to optimize the competition metrics.

### Loss Components & Weights
$$\mathcal{L}_{total} = \sum w_i \cdot \mathcal{L}_i$$

| Loss Term | Weight | Purpose |
| :--- | :--- | :--- |
| **Refined DiceCE** | `0.28` | Primary segmentation accuracy on the refined output. |
| **clDice** | `0.18` | **Topology Preservation.** Penalizes breaks in the skeleton (lowers $\beta_0$ errors) and spurious loops ($\beta_1$). |
| **Skeleton Recall** | `0.10` | Forces the model to recall the thin topological core of the sheet. |
| **Z-Continuity** | `0.08` | **Novelty.** Penalizes abrupt changes between adjacent Z-slices to prevent fragmentation. |
| **Boundary** | `0.06` | Sharpens surface edges using weighted BCE on surface voxels. |
| **FP Penalty** | `0.15` | Penalizes False Positives in background regions (dust suppression). |
| **Auxiliary** | `0.15` | Includes Centerline MSE, Vector Cosine Distance, and Deep Supervision. |

*Optimization:* trained with **AdamW** and **Cosine Annealing Warm Restarts**.

---

## 5. Inference & Post-Processing Pipeline
Inference is performed using a sliding window approach with robust geometric filtering.

### 5.1. Sliding Window Inference
* **Chunking:** The volume is split into overlapping chunks (e.g., $128^3$).
* **Blending:** Predictions are merged using a **Gaussian Weight Map**, giving higher trust to the center of the patch and lower trust to the edges to avoid boundary artifacts.
* **TTA (Test-Time Augmentation):** We apply 4x Rotational TTA ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) and average the logits to improve robustness.

### 5.2. Post-Processing Stack
1.  **Frangi Surface Filter:** A Hessian-based filter (scales 1.0-3.0) that detects plate-like structures. This enhances the sheet signal while suppressing blob-like "dust" noise.
2.  **Hysteresis Thresholding:**
    * **High Threshold ($0.90$):** Identifies "sure" sheet voxels.
    * **Low Threshold ($0.35$):** Identifies "potential" sheet voxels.
    * *Logic:* Potential voxels are kept only if they are connected to a "sure" voxel.
3.  **Anisotropic Closing:** Applies morphological closing with a kernel sized $(Z=1, XY=0)$ to bridge gaps between Z-slices.
4.  **Dust Removal:** Removes connected components smaller than 500 voxels.

---

## 6. Results & Visualization
The following images demonstrate the model's performance on validation samples.

### Sample 1: Handling Folded Layers
The model successfully disentangles tightly packed layers in a highly folded region. Note the sharp definition of the sheet boundaries despite the low contrast of the Raw CT.

<img width="950" height="315" alt="image" src="https://github.com/user-attachments/assets/dd3df12b-5deb-4c93-9000-a1f16b49cf0f" />

*Figure 1: Left: Raw CT slice. Center: Ground Truth Mask. Right: VNet-Mamba Prediction (Dice: 0.516). The model correctly identifies the diagonal orientation of the sheets.*

### Sample 2: Dense Spiral Segmentation
This complex region features multiple vertical layers. The Mamba Z-Block effectively tracks the "Sheet-Gap" pattern, preventing the merging of parallel layers.
<img width="950" height="315" alt="image" src="https://github.com/user-attachments/assets/e4a423c9-66d5-4bfe-9eef-b9b43af5bd02" />


*Figure 2: High-fidelity segmentation of vertical scroll layers (Dice: 0.604).*



## 7. How to Reproduce

### Precomputation
Run the precomputation script to generate the 6-channel dataset.
```bash
python code/precomputation.py

```

### Training

Start the training loop (supports resuming from checkpoints).

```bash
python code/vnet-mamba-train.py

```

### Inference

Generate submission zip files for the competition.

```bash
python code/inference.py
