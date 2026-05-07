# Implicit Surface Reconstruction

## Abstract

Point samples are compact and easy to acquire, but by themselves they do not
define a continuous surface that can be rendered, compared, or used by downstream
geometry algorithms. This project turns oriented 2D point clouds into explicit
closed contours by first estimating a smooth implicit signed field with Implicit
Moving Least Squares and then extracting its zero level set with Marching
Squares. The implementation is organized as a reproducible reconstruction
workspace around the CS479 assignment: the original notebook remains preserved,
while the root project provides reusable modules, command-line experiments,
synthetic stress tests, real-shape benchmarks, and report-ready visual assets.

The evaluation goes beyond the assignment input by reconstructing public real
object outlines from the 2D Shape Structure Dataset. The extended benchmark
covers 24 objects with thin limbs, sharp corners, concavities, and long narrow
parts. The visualizations show how the implicit field forms as oriented support
becomes denser, and the metrics quantify both local field accuracy and extracted
contour quality.

## Output Gallery

### Hard Real-Surface Formation

![Hard Surface Formation](outputs/readme_assets/hard_surfaces_progress.gif)

The animation shows four difficult real shape curves as the available oriented
samples increase from sparse support to the full 900-sample reconstruction. IMLS
is a direct weighted estimator rather than an iterative optimizer, so the GIF
uses sample density as pseudo-time: the field stabilizes as the local support
around sharp corners, thin limbs, and concave regions becomes denser.

### Extended Real-Shape Gallery

![Extended Real Shape Gallery](outputs/real_shape_benchmark_extended/contour_gallery.png)

Black curves are polygon/SDF ground truth from the real shape JSON files. Blue
curves are the Marching Squares zero contours extracted from the reconstructed
IMLS field. Orange points are the oriented boundary samples used by the
reconstructor.

### Metric Dashboard

![Extended Metric Dashboard](outputs/real_shape_benchmark_extended/metric_dashboard.png)

This dashboard ranks the extended real-data results by local-band field error
and compares contour distance, sign agreement, and extracted segment counts.

### Four Hard Cases

#### Deer: thin limbs

![Deer Progress](outputs/readme_assets/deer-1_progress.gif)

Thin appendages are difficult because a small support radius can miss opposing
sides of a limb until enough samples are present. The local field becomes
usable early, but the final contour needs dense support to avoid broken or
shifted limb boundaries.

#### Butterfly: concave wings

![Butterfly Progress](outputs/readme_assets/butterfly-1_progress.gif)

The butterfly has deep concavities and close-by contour branches. The local
signed field can match the near-boundary sign pattern while still producing a
larger Hausdorff error when a wing notch is slightly misplaced.

#### Bat: sharp silhouette

![Bat Progress](outputs/readme_assets/bat-1_progress.gif)

The bat silhouette has many corners and high-curvature transitions. The field
forms quickly, but the contour geometry improves noticeably once samples cover
the sharp edge changes more uniformly.

#### Elephant: long trunk

![Elephant Progress](outputs/readme_assets/elephant-1_progress.gif)

The elephant curve combines a large body with a long, narrow trunk. Sparse
samples reconstruct the broad body first; the trunk and small detail stabilize
later as the support fills in.

## Setup

```shell
pip install -r requirements.txt
```

Core dependencies:

- `numpy`
- `torch`
- `matplotlib`
- `PyYAML`
- `nbformat`
- `nbclient`
- `ipykernel`

## Data Layout

```text
data/
  input.pkl                 # assignment oriented points and normals
  gt.pkl                    # assignment scalar field and contour
  real_shapes/
    extended_manifest.json  # real-shape source and selected file list
    json/
      apple-1.json
      bat-1.json
      ...
```

The original assignment snapshot is preserved at
`works/CS479-Assignment-MLS-MS/`. The completed root notebook is
`main.ipynb`.

## Execution Order

Run the assignment reconstruction:

```shell
python evaluation/evaluate.py --config configs/reconstruction.yaml
```

Run synthetic stress tests:

```shell
python evaluation/benchmark_synthetic.py --config configs/synthetic_benchmark.yaml
```

Run the default public real-shape benchmark:

```shell
python evaluation/benchmark_real_shapes.py --config configs/real_shape_benchmark.yaml
```

Run the extended real-shape benchmark and README galleries:

```shell
python evaluation/benchmark_real_shapes.py --config configs/real_shape_benchmark_extended.yaml
python evaluation/build_real_shape_gallery.py --benchmark-dir outputs/real_shape_benchmark_extended
python evaluation/build_readme_assets.py --data-dir data/real_shapes/json --output-dir outputs/readme_assets
```

## Oriented Boundary Samples

Each surface is represented by samples

```math
\mathcal{P} = \{(\mathbf{p}_i, \mathbf{n}_i)\}_{i=1}^{N},
```

where `p_i in R^2` is a boundary point and `n_i` is its outward normal. For the
assignment data, these come from `input.pkl`. For the real-shape benchmark, the
JSON boundary curve is normalized, uniformly resampled, and converted into
oriented samples.

The real-shape benchmark also builds a polygon signed-distance field used only
for evaluation:

```math
d_{\text{gt}}(\mathbf{x}) =
\begin{cases}
-\min_{\mathbf{y}\in\partial\Omega}\|\mathbf{x}-\mathbf{y}\|_2, & \mathbf{x}\in\Omega, \\
\min_{\mathbf{y}\in\partial\Omega}\|\mathbf{x}-\mathbf{y}\|_2, & \mathbf{x}\notin\Omega.
\end{cases}
```

This gives controlled quantitative feedback even when the raw object is a real
curve rather than a synthetic analytic shape.

## Implicit Field Reconstruction

For each query point `x`, IMLS estimates a signed value by averaging local plane
offsets:

```math
f(\mathbf{x}) =
\frac{\sum_i w_i(\mathbf{x})\,(\mathbf{x}-\mathbf{p}_i)^\top \mathbf{n}_i}
     {\sum_i w_i(\mathbf{x})}.
```

The weight for sample `i` is

```math
w_i(\mathbf{x}) =
\frac{1}{k_i}
\exp\left(-\frac{\|\mathbf{x}-\mathbf{p}_i\|_2^2}{\epsilon^2}\right),
```

where `epsilon` controls local support and `k_i` is the number of neighboring
samples within `epsilon` of `p_i`. The `1/k_i` factor reduces bias where a curve
has locally dense samples.

The implementation evaluates these weights in shifted log space:

```math
\log w_i = -\|\mathbf{x}-\mathbf{p}_i\|_2^2/\epsilon^2 - \log k_i.
```

Subtracting the maximum log weight per query keeps far-field queries numerically
stable while preserving the normalized weighted average.

## Contour Extraction

After evaluating `f(x)` on a grid, Marching Squares visits every grid cell. A
cell has four corner signs, encoded as a 4-bit case:

```math
c =
\sum_{j=0}^{3} 2^j \mathbf{1}\{F_j > \ell\},
```

where `ell = 0` is the iso-level. The lookup table maps each case to one or two
intersected edge pairs. Each edge intersection is linearly interpolated:

```math
\alpha = \frac{\ell - F_a}{F_b - F_a},
\qquad
\mathbf{q} = \mathbf{x}_a + \alpha(\mathbf{x}_b-\mathbf{x}_a).
```

The final contour is the collection of all extracted line segments. For real and
synthetic benchmarks, a `contour_support_radius` masks out far-field cells so
unsupported IMLS extrapolation is not counted as real geometry.

## Evaluation Metrics

The assignment-style scalar field metric is the sorted absolute error at a high
percentile:

```math
E_{90} =
\operatorname{quantile}_{0.90}
\left(|f_{\text{pred}}(\mathbf{x}) - f_{\text{gt}}(\mathbf{x})|\right).
```

The real benchmark also reports the same quantity inside the local support band,
which is more meaningful for IMLS because the method is local:

```math
B = \{\mathbf{x}: \min_i\|\mathbf{x}-\mathbf{p}_i\|_2 \le r\}.
```

Contour geometry is measured with a symmetric segment-based Hausdorff distance:

```math
H(A,B) =
\max \left(
\max_{a\in A}\min_{b\in B} d(a,b),
\max_{b\in B}\min_{a\in A} d(b,a)
\right).
```

Topology is summarized with the degree-2 vertex ratio. A clean closed contour
should have most vertices connected to exactly two contour segments.

## Current Results

### Assignment Data

| Output | Value |
| --- | ---: |
| Input samples | 1200 |
| Grid shape | 90 x 160 |
| Contour segments | 1866 |
| Top-90 field error | 0.012131 |
| Hausdorff distance | 0.034139 |
| Degree-2 ratio | 1.000000 |

Main outputs:

- `outputs/reconstruction/points_normals.png`
- `outputs/reconstruction/implicit_field.png`
- `outputs/reconstruction/contours.png`
- `outputs/reconstruction/implicit_values.npy`
- `outputs/reconstruction/contours.npy`

### Extended Real-Shape Benchmark

| Split | Shapes | Mean band top-90 error | Mean Hausdorff | Mean band sign agreement |
| --- | ---: | ---: | ---: | ---: |
| Public real shape curves | 24 | 0.009875 | 0.022124 | 0.986596 |

Best local-band reconstructions:

| Shape | Band top-90 error | Hausdorff | Band sign agreement |
| --- | ---: | ---: | ---: |
| `shoe-1` | 0.002648 | 0.011011 | 0.994249 |
| `guitar-1` | 0.003338 | 0.006495 | 0.992461 |
| `spoon-1` | 0.003619 | 0.007507 | 0.994521 |
| `bottle-01` | 0.004488 | 0.007691 | 0.991276 |
| `key-1` | 0.004826 | 0.007049 | 0.994997 |

Hardest cases:

| Shape | Why It Is Hard | Band top-90 error | Hausdorff | Behavior |
| --- | --- | ---: | ---: | --- |
| `deer-1` | thin limbs and antlers | 0.020815 | 0.022591 | Needs dense support to preserve narrow parts. |
| `butterfly-1` | deep concave wing notches | 0.017116 | 0.142386 | Local sign is good, but one misplaced notch raises Hausdorff. |
| `bat-1` | sharp silhouette transitions | 0.014204 | 0.017437 | Corners stabilize after mid-density sampling. |
| `elephant-1` | long trunk plus large body | 0.013743 | 0.027188 | Broad body forms first; trunk stabilizes later. |

### Progression Diagnostics

The README GIFs use increasing sample fractions to show how the implicit field
forms:

| Shape | 6% samples band90 | 6% samples H | 100% samples band90 | 100% samples H |
| --- | ---: | ---: | ---: | ---: |
| `deer-1` | 0.039729 | 0.115419 | 0.020691 | 0.032528 |
| `butterfly-1` | 0.021737 | 0.119679 | 0.017356 | 0.122127 |
| `bat-1` | 0.010045 | 0.110364 | 0.014191 | 0.018071 |
| `elephant-1` | 0.018412 | 0.101056 | 0.013613 | 0.027414 |

The field error usually improves steadily as support gets denser. Hausdorff
distance can be less monotonic on highly concave shapes because one small
topological or notch error dominates the maximum contour distance.

## Project Layout

- `configs/`: YAML configurations for assignment, synthetic, and real-shape runs.
- `src/`: core data loading, IMLS, grid, Marching Squares, reconstruction, and metrics.
- `evaluation/`: runnable benchmark and report-asset scripts.
- `modules/experiment.py`: assignment-style experiment orchestration.
- `utils/`: plotting, logging, and summary visualization helpers.
- `outputs/`: generated arrays, reports, metrics, PNGs, and GIFs.
- `data/`: assignment data and downloaded real-shape JSON curves.
- `works/CS479-Assignment-MLS-MS/`: original assignment repository snapshot.

## References

- 2D Shape Structure Dataset: `https://2dshapesstructure.github.io/`
- Dataset JSON repository: `https://github.com/2dshapesstructure/dataset-processing`
- CS479 assignment snapshot: `works/CS479-Assignment-MLS-MS/README.md`
