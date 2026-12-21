# Surface Reconstruction from Range Scans under Visibility Constraints

![Reconstructions from noisy scans, scans with outliers, and real LiDAR](assets/teaser.jpg)

**[Paper](https://arxiv.org/abs/2610.18005)** | **[Project page](https://gabriellenain.github.io/visibility-recon/)**

[Gabriel Lenain](https://gabriellenain.github.io/)<sup>1,2</sup>, [Edmond Boyer](https://eboyerfr.github.io/)<sup>3</sup>, [Jean Ponce](https://www.di.ens.fr/~ponce/)<sup>2,4</sup>\
<sup>1</sup>Inria Paris, <sup>2</sup>École normale supérieure (ENS-PSL), <sup>3</sup>Univ. Grenoble Alpes, Inria, CNRS, Grenoble INP, LJK, <sup>4</sup>New York University

Official implementation of the paper "Surface Reconstruction from Range Scans under Visibility Constraints".

Abstract:
*Surface reconstruction from range scans is challenging in the presence of noise and outliers, as fidelity to observations must be balanced against sensitivity to measurement errors. Yet, most neural approaches discard the sensor positions and corresponding visibility information, compensating for this loss with geometric priors or regularization terms. We instead formulate surface reconstruction as robust regression of the predicted first surface intersection along each acquisition ray against its measured depth, which penalizes predicted surface intersections within the segment between the sensor and the observed point. We represent the surface as the zero set of a 1-Lipschitz multi-layer perceptron, allowing the use of linearly convergent sphere tracing to compute the first hit, and use a robust Huber loss for regression. Our formulation requires neither oriented normals, sampled off-surface points, nor an eikonal loss. Comparisons with the state of the art on synthetic and real data with varying levels of noise and outlier contamination demonstrate competitive performance on clean data and much improved fidelity and robustness under even moderate corruption. Our analysis further confirms a trade-off between fidelity and robustness: greater fitting capacity improves data fidelity in the clean case but increases sensitivity to the measurement errors inherent in real acquisitions, with a sweet spot typically emerging at intermediate capacity.*

## Method

Each measurement is a sensor position $c_i$ and a point $p_i$, seen along the unit direction $d_i$ at depth $t_i$. We fit a field $f_\theta$ whose first zero along each ray matches the measured depth:

```math
\min_\theta \; \mathbb{E}_i \Bigl[ \rho_\delta \bigl( w_{\theta,i} \, (t_i(\theta) - t_i) \bigr) \Bigr],
\qquad t_i(\theta) = \inf \{ t \ge 0 : f_\theta(c_i + t \, d_i) = 0 \}
```

- **First hit.** $t_i(\theta)$ is found by sphere tracing and differentiated with the implicit function theorem.
- **Loss.** $\rho_\delta$ is the Huber penalty. The weight $w_{\theta,i}$ is the cosine of the incidence angle, which turns the depth error into a distance to the surface. It is the only loss.
- **Field.** $f_\theta$ is an MLP of convex potential layers with MaxMin activations, 1-Lipschitz by construction.
- **Positional encoding.** One integer, `L`, sets the trade-off: larger values fit clean scans more closely, smaller values resist noise better.
- **Rescaling.** Every 50 steps the field is divided by its largest sampled slope, for faster tracing. Rescaled or encoded fields are no longer formally 1-Lipschitz; `--L 0 --rescale-every 0` keeps the guarantee, up to the estimate of the layers' spectral norms.

## Results

Chamfer distance on the Surface Reconstruction Benchmark, as reported in the paper (mean over five shapes, lower is better).

| Method | Clean ($\lambda=0$) | Noise ($\lambda=1$) | Clean ($\alpha=0$) | Outliers ($\alpha=0.2$) |
|:--|:-:|:-:|:-:|:-:|
| **Ours** (`L=0`) | 0.163 | **0.310** | 0.155 | 0.173 |
| **Ours** (`L=2`) | 0.127 | 0.381 | 0.119 | **0.122** |
| **Ours** (`L=6`) | 0.133 | 0.542 | 0.127 | 0.414 |
| DiGS | **0.108** | 0.610 | 0.106 | 2.927 |
| NSH | 0.115 | 0.503 | **0.101** | 1.544 |
| StEik | 0.113 | 0.534 | 0.110 | 3.263 |
| HotSpot | 0.127 | 0.591 | 0.135 | 2.835 |
| DiffCD | 0.128 | 0.415 | 0.123 | 3.354 |
| Neural-Pull | 0.208 | 0.450 | 0.169 | 3.420 |
| SPSR | 0.204 | 0.358 | 0.187 | 4.917 |
| iPSR | 0.162 | 0.342 | 0.150 | 2.922 |
| Labatut et al. | 0.137 | 0.410 | 0.128 | 0.144 |

The noise and outlier scans have different ray sets, hence the two clean columns. The paper has the remaining baselines, normal consistency, ShapeNet, ARKitScenes and KITTI.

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

No normals are needed. The scan is centered and scaled automatically, and the mesh is written back in the input frame. All sensors must lie outside the bounding sphere of the points, so crop large scenes around the object first. If the file has a key `obj_r`, the scan is taken as already normalized.

## Reconstruction

```bash
python fit.py scan.npz --out runs/scan
```

This writes the mesh `runs/scan/mesh.ply`, the weights `field.pt` and the settings `config.json`. The defaults are the settings used for `L=2` in the paper.

### Good to know

- For heavy noise, use `--L 0`. For clean, dense scans, try `--L 6`.
- The Huber threshold is set from the point spacing: 0.005 if the scan has outliers, 0.05 otherwise. Set it by hand with `--huber-delta`.
- Tracing calls are replayed as CUDA graphs, which makes training 1.7 to 2 times faster on an RTX 6000. Rounding then differs slightly from plain PyTorch; `--no-trace-graph` turns it off.
- Sphere tracing stops after 256 iterations at most, as in our runs (the paper states 192). With rescaling, rays need 18 (`L=0`) to 43 (`L=6`) iterations on average.
- The incidence weights are divided by their batch mean, so that they do not change the scale of the loss.
- Meshes use 512 samples along the shortest side, as in the paper. Lower `--mesh-res` if memory is short.

## Code

```
fit.py               training and mesh extraction
inits/               field weights fitted to the initial sphere, for L = 2, 4, 6
onelip/
  model.py           1-Lipschitz field, positional encoding
  sphere_tracing.py  sphere tracing, implicit gradient at the first hit
  trace_graph.py     CUDA-graph replay of the tracing calls
  mesh_io.py         marching cubes, Chamfer distance and normal consistency
```

The scripts that generate the benchmark scans and the paper's evaluation are not included.

## Acknowledgments and Citation

This work was supported in part by the French government under management of Agence Nationale de la Recherche as part of the "France 2030" program, PR[AI]RIE-PSAI project, reference ANR-23-IACL-0008. J.P. was supported in part by the Louis Vuitton/ENS chair in artificial intelligence, the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korean Government (MSIT) (No. RS-2024-00457882, National AI Research Lab Project), and a Global Distinguished Professorship at the Courant Institute of Mathematical Sciences and the Center for Data Science at New York University. This work was granted access to the HPC resources of IDRIS under the allocation AD011017910 made by GENCI.

If you use this code, please cite:

```bibtex
@article{lenain2026visibility,
  title   = {Surface Reconstruction from Range Scans Under Visibility Constraints},
  author  = {Lenain, Gabriel and Boyer, Edmond and Ponce, Jean},
  journal = {arXiv preprint arXiv:2610.18005},
  year    = {2026}
}
```

## License

This code is released under the [GNU Affero General Public License v3.0](LICENSE).
