# Surface Reconstruction from Range Scans under Visibility Constraints

### ICLR 2027

![Reconstructions from noisy scans, scans with outliers, and real LiDAR](assets/teaser.jpg)

**[Paper](https://arxiv.org/abs/2610.18005)** | **[Project page](https://gabriellenain.github.io/visibility-recon/)**

[Gabriel Lenain](https://gabriellenain.github.io/)<sup>1,2</sup>, [Edmond Boyer](https://eboyerfr.github.io/)<sup>3</sup>, [Jean Ponce](https://www.di.ens.fr/~ponce/)<sup>2,4</sup>\
<sup>1</sup>Inria Paris, <sup>2</sup>École normale supérieure (ENS-PSL), <sup>3</sup>Univ. Grenoble Alpes, Inria, CNRS, Grenoble INP, LJK, <sup>4</sup>New York University

Official implementation of the paper "Surface Reconstruction from Range Scans under Visibility Constraints", accepted to ICLR 2027.

Abstract:
*Surface reconstruction from range scans is challenging in the presence of noise and outliers, as fidelity to observations must be balanced against sensitivity to measurement errors. Yet, most neural approaches discard the sensor positions and corresponding visibility information, compensating for this loss with geometric priors or regularization terms. We instead formulate surface reconstruction as robust regression of the predicted first surface intersection along each acquisition ray against its measured depth, which penalizes predicted surface intersections within the segment between the sensor and the observed point. We represent the surface as the zero set of a 1-Lipschitz multi-layer perceptron, allowing the use of linearly convergent sphere tracing to compute the first hit, and use a robust Huber loss for regression. Our formulation requires neither oriented normals, sampled off-surface points, nor an eikonal loss. Comparisons with the state of the art on synthetic and real data with varying levels of noise and outlier contamination demonstrate competitive performance on clean data and much improved fidelity and robustness under even moderate corruption. Our analysis further confirms a trade-off between fidelity and robustness: greater fitting capacity improves data fidelity in the clean case but increases sensitivity to the measurement errors inherent in real acquisitions, with a sweet spot typically emerging at intermediate capacity.*

## Method

Each measurement is a sensor position $c_i$ and a point $p_i$, seen along the unit direction $d_i$ at depth $t_i$. We fit a field $f_\theta$ whose first zero along each ray matches the measured depth:

```math
\min_\theta \; \mathbb{E}_i \Bigl[ \rho_\delta \bigl( w_{\theta,i} \, (t_i(\theta) - t_i) \bigr) \Bigr],
\qquad t_i(\theta) = \inf \{ t \ge 0 : f_\theta(c_i + t \, d_i) = 0 \}
```

- **First hit.** $t_i(\theta)$ is found by sphere tracing and differentiated with the implicit function theorem.
- **Loss.** $\rho_\delta$ is the Huber penalty. The weight $w_{\theta,i}$ is the cosine of the incidence angle, which turns the depth error into a distance to the surface.
- **Field.** $f_\theta$ is an MLP composed of convex potential layers with MaxMin activations, 1-Lipschitz by construction.
- **Positional encoding.**  Larger values of the PE level L fit clean scans more closely and smaller values are more robust to corruption.

## Results

![Chamfer distance against scanner noise and outlier fraction](assets/robustness.png)

*Chamfer distance on the Surface Reconstruction Benchmark, mean over five shapes, lower is better.*

The paper compares 13 baselines and also covers ShapeNet, ARKitScenes and KITTI datasets. Full results are available in the paper. 

## Setup

```bash
pip install -r requirements.txt
```

Training needs a CUDA GPU. The CPU works for small tests only.

## Data

A scan is an `.npz` file with two arrays:

| Key | Shape | Content |
|:--|:-:|:--|
| `o` | (N, 3) | sensor position of each measurement |
| `p` | (N, 3) | measured point |

No normals are needed. The scan is centered and scaled automatically and the mesh is written back in the input frame. If the file has a key `obj_r`, the scan is taken as already normalized.

### Scans of the paper

| Dataset | Content | How to get it |
|:--|:--|:--|
| SRB | 5 shapes: scanner noise 0, 0.125, 0.25, 0.5, 0.75, 1; outliers 0, 5, 10, 20%; 10% ray-aligned outliers | `python prepare_data.py srb` |
| ShapeNet | 65 shapes, 3K points: isotropic and ray-aligned noise | `python prepare_data.py shapenet` |
| ARKitScenes | sofa, 2.34M iPad LiDAR points, with the FARO reference | [arkitscenes.zip](https://github.com/gabriellenain/surface-reconstruction-from-range-scans/releases/download/data-v1/arkitscenes.zip) (69 MB) |
| KITTI | static urban block, 811K points | [kitti.zip](https://github.com/gabriellenain/surface-reconstruction-from-range-scans/releases/download/data-v1/kitti.zip) (12 MB) |

`prepare_data.py` downloads the original data from its authors and rebuilds our scans, with the reference meshes, in `data/`. It only fetches the files it needs. Unzip the two archives in `data/` as well.

Sources and terms of use:

- **SRB.** The shapes are from [Berger et al.](https://doi.org/10.1145/2451236.2451246). The clean scans and the scans at noise 1 are from the [DSR benchmark](https://github.com/raphaelsulzer/dsr-benchmark) of Sulzer et al. We made the other noise levels and the outliers.
- **ShapeNet.** We scan the watertight meshes of [Occupancy Networks](https://github.com/autonomousvision/occupancy_networks), as the scanner of [mesh-tools](https://github.com/raphaelsulzer/mesh-tools) does. You must accept the [ShapeNet terms](https://shapenet.org/terms) (non-commercial research and education).
- **ARKitScenes.** Cropped from capture 47334105 of [ARKitScenes](https://github.com/apple/ARKitScenes), under [Apple's license](https://github.com/apple/ARKitScenes/blob/main/LICENSE).
- **KITTI.** Cropped and filtered from drive 2011_09_26_drive_0009 of [KITTI Raw](https://www.cvlibs.net/datasets/kitti/), under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).

Please cite the original datasets if you use these scans.

## Reconstruction

```bash
python fit.py scan.npz --out runs/scan
```

This writes the mesh `runs/scan/mesh.ply`, the weights `field.pt` and the settings `config.json`. The defaults are the settings used for `L=2` in the paper.

Settings of the paper for `L=2`:

```bash
# SRB
python fit.py data/srb/noise/gargoyle_1.npz --out runs/gargoyle
# ShapeNet
python fit.py data/shapenet/isotropic/<name>.npz --out runs/<name> --steps 5000 --batch 16384 --huber-delta 0.05 --miss-weight 5
# ARKitScenes
python fit.py data/arkitscenes/sofa.npz --out runs/sofa --huber-delta 0.016 --no-cos-weight
```

### Good to know

- For heavy noise, use `--L 0`. For clean, dense scans, try `--L 6`.
- The Huber threshold is set from the point spacing: 0.005 if the scan has outliers, 0.05 otherwise. Set it by hand with `--huber-delta`.
- Sphere tracing stops after 256 iterations at most, as in our runs (the paper states 192). With rescaling, rays need 18 (`L=0`) to 43 (`L=6`) iterations on average.
- The incidence weights are divided by their batch mean, so that they do not change the scale of the loss.
- Meshes use 512 samples along the shortest side, as in the paper. Lower `--mesh-res` if memory is short.

## Evaluation

```bash
python evaluate.py runs/scan/mesh.ply gt.ply
```

This is the protocol of our SRB tables: Chamfer distance on 1M points per mesh and normal consistency on 100k. Meshes are extracted on the same grid as [DiGS](https://github.com/Chumbyte/DiGS). With `--scan scan.npz`, distances are in the original units (`world_scale` and `world_centre` in the file).

## Code

```
fit.py               training and mesh extraction
evaluate.py          Chamfer distance and normal consistency
prepare_data.py      SRB and ShapeNet scans of the paper
shapenet_models.txt  the 65 ShapeNet test shapes
inits/               field weights fitted to the initial sphere, for L = 2, 4, 6
onelip/
  model.py           1-Lipschitz field, positional encoding
  sphere_tracing.py  sphere tracing, implicit gradient at the first hit
  trace_graph.py     CUDA-graph replay of the tracing calls
  mesh_io.py         marching cubes
```

## Acknowledgments and Citation

This work was supported in part by the French government under management of Agence Nationale de la Recherche as part of the "France 2030" program, PR[AI]RIE-PSAI project, reference ANR-23-IACL-0008. J.P. was supported in part by the Louis Vuitton/ENS chair in artificial intelligence, the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korean Government (MSIT) (No. RS-2024-00457882, National AI Research Lab Project), and a Global Distinguished Professorship at the Courant Institute of Mathematical Sciences and the Center for Data Science at New York University. This work was granted access to the HPC resources of IDRIS under the allocation AD011017910 made by GENCI.

If you use this code, please cite:

```bibtex
@inproceedings{lenain2027visibility,
  title     = {Surface Reconstruction from Range Scans under Visibility Constraints},
  author    = {Lenain, Gabriel and Boyer, Edmond and Ponce, Jean},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

This code is released under the [GNU Affero General Public License v3.0](LICENSE). The ShapeNet scanner in `prepare_data.py` is adapted from [mesh-tools](https://github.com/raphaelsulzer/mesh-tools), under the [MIT License](licenses/mesh-tools.txt).
