# FNES: the Fermat-Newton eikonal solver

First-arrival traveltimes, rays and amplitudes in 2-D and 3-D velocity models, for one source or for every pair of points. At nearly machine precision. The media are isotropic: the
velocity does not depend on the direction of the ray.

> **This is a research project under active development.** Its goal is an eikonal solver that is
> - **compact**, inspired by the neural eikonal solver [NES](https://github.com/sgrubas/NES) [1]: a few hundred to a few thousand numbers per model, no grid of traveltimes;
> - **accurate**, inspired by ray bending [2, 3]: every ray is bent until its traveltime is stationary, nearly to machine precision;
> - **differentiable**, inspired by NES: all derivatives are in closed form, ready for amplitudes and inversions;
> - **fast**: training and 10,000 rays take seconds to minutes on a laptop.
>
> The interface may still change. The present limits are in [Accuracy and what can go wrong](#accuracy-and-what-can-go-wrong).

![Marmousi: wavefronts, rays, amplitude, and rays between pairs of points](/../media/marmousi.png)

![Marmousi: the ray while the receiver moves, and while both ends move](/../media/marmousi_move.gif)

*A 7 x 3.5 km part of the Marmousi2 model [10], slightly smoothed, on a grid of 561 x 281 samples. In the animation one end of a ray moves (left), or both
ends do (right).*

## Contents

- [How it works](#how-it-works)
- [Velocity model](#velocity-model): [interpolation](#interpolation), [analytic formula](#analytic-formula)
- [Code example](#code-example)
- [Installation](#installation)
- [Gallery](#gallery): [slow lens](#a-slow-lens), [city](#routes-through-a-city), [size and time](#size-and-time)
- [Comparison with other solvers](#comparison-with-other-solvers): [convergence](#convergence)
- [Theory](#theory): [idea and contribution](#idea-and-contribution), [workflow](#workflow), [key equations](#key-equations), [ablation study](#ablation-study),
  [accuracy and what can go wrong](#accuracy-and-what-can-go-wrong)
- [Hyperparameters of FNES](#hyperparameters-of-fnes)
- [Citation and license](#citation-and-license)
- [References](#references)

## How it works

![The idea of FNES: several smooth global functions, one per branch of rays, find the neighbourhood of a ray, and ray bending makes the ray exact](/../media/idea.png)

## Velocity model

A model is a box, 2-D or 3-D, with velocities from samples or from a formula. `medium.v(X)` returns the velocities that FNES uses.
All parameters are explained under [Hyperparameters](#hyperparameters-of-fnes).

### Interpolation

The samples become a smooth spline, a closed-form function of the coordinates.

#### 1. Regular grid

```python
medium = fnes.Grid(V, xmin=(0, 0), xmax=(10, 4))
```

`V[i, j]` is the velocity at (x<sub>i</sub>, z<sub>j</sub>), in 3-D `V[i, j, k]` at (x<sub>i</sub>, y<sub>j</sub>, z<sub>k</sub>).

#### 2. Irregular grid

```python
medium = fnes.Grid.from_axes([x, z], V)            # a grid of uneven spacing
medium = fnes.Grid.from_points(P, values)          # scattered samples
```

Both resample the velocities to a regular grid.

### Analytic formula

```python
medium = fnes.Formula('v0 + g * z', xmin=(0, 0), xmax=(10, 4), params=dict(v0=1.5, g=0.4))
```

Formulas need sympy (`fnes[formula]`) and run on the CPU only.

## Code example

One source:

```python
import numpy as np
import fnes

V = ...                                                 # velocities on a regular grid
medium = fnes.Grid(V, xmin=(0, 0), xmax=(10, 4))

solver = fnes.FNES(medium, xs=(5, 0))                   # one source
solver.fit()                                            # once per model and source

X = np.random.default_rng(0).uniform((0, 0), (10, 4), (1000, 2))
r = solver.solve(X)                                     # receivers (n, 2), anywhere in the box
r.T                                                     # traveltimes (n,)
r.gradient                                              # dT/dx (n, 2), the slowness vectors
r.rays(101)                                             # points along the rays (n, 101, 2)
r.amplitude, r.spreading                                # ray-theoretical amplitude, geometrical spreading (n,)
J = r.frechet()                                         # dT/dV, a linear operator: J @ dV.ravel(), J.T @ residual

solver.save('solver.npz')                               # the trained polynomials and the model, not the solved rays
solver = fnes.FNES.load('solver.npz')
```

Any pair of points:

```python
solver = fnes.FNES(medium)                              # no source
solver.fit()                                            # once per model

r = solver.solve(np.c_[Xs, Xr])                         # pairs (n, 4), or (n, 6) in 3-D
r.gradient, r.source_gradient                           # dT/dx_r, dT/dx_s (n, 2)
r.dT, r.d2T                                             # first and second derivatives (n, 4), (n, 4, 4), in the order (x_s, x_r)

r = solver.solve(np.c_[Xs, Xr], thorough=True)          # slower, finds more first arrivals in rough models
```

`T(a, b) = T(b, a)` for all pairs of a call.

Notebook: [from an array of velocities to figures and saved files](notebooks/01_velocity_model.ipynb) (needs matplotlib).

## Installation

```bash
pip install "fnes @ git+https://github.com/sgrubas/FNES"
pip install "fnes[gpu] @ git+https://github.com/sgrubas/FNES"        # for an NVIDIA GPU
pip install "fnes[formula] @ git+https://github.com/sgrubas/FNES"    # velocity models from formulas (sympy)
```

- **Compilation.** numba compiles FNES once per computer: about a minute at the first `import fnes`, and another at the first 3-D solver.
  `fnes.compile_kernels(dim=(2, 3))` does it beforehand, `fnes.compile_kernels(device='gpu')` for the GPU.
- **GPU.** Only NVIDIA's driver is needed; pip brings the CUDA libraries (2 GB). Without a usable GPU the CPU is taken, and `fnes.compile_kernels(device='gpu')` says what is missing.
- **Systems.** Tested on Linux and Windows, not on macOS.
- **Size.** 0.5 MB. The pictures (6.5 MB) are on the branch [`media`](https://github.com/sgrubas/FNES/tree/media), which `pip` leaves out, and so does
  `git clone --single-branch https://github.com/sgrubas/FNES`.

## Gallery

Wavefronts, rays and amplitudes for one source, and rays between pairs of points; default settings but `neighbours=24`. Where an amplitude map is white, there is a ray, but its amplitude
is below the scale. **More models, and all animations, are on the [gallery page](https://github.com/sgrubas/FNES/tree/media):** velocity growing with depth, layers with a fault, salt in 3-D.

### A slow lens

```math
v(x, z) = 2 - a \, \exp\left( - \frac{(x - 4)^2 + (z - 2.5)^2}{w^2} \right), \qquad a = 1, \quad w = 1
```

```python
medium = fnes.Formula('2 - a * exp(-((x - 4)**2 + (z - 2.5)**2) / w**2)', (0, 0), (10, 5), params=dict(a=1, w=1))
```

The first arrivals go around the lens on both sides.

![A slow lens: wavefronts, rays, amplitude, and rays between pairs of points](/../media/lens.png)

Animations: [the ray while its ends move](https://github.com/sgrubas/FNES/blob/media/lens_move.gif), [the seven steps](https://github.com/sgrubas/FNES/blob/media/lens_steps.gif).

### Routes through a city

The urban map of [11] on a grid of 401 x 401 samples: `V` is one over the cost per km, `T` the cost of the cheapest route. A km costs 1.4 to 3.2 in traffic and 100 in
the water, so that the routes turn around the lakes and take the only bridge.

![Routes through a city: wavefronts, rays, amplitude, and rays between pairs of points](/../media/city.png)

Animations: [the ray while its ends move](https://github.com/sgrubas/FNES/blob/media/city_move.gif), [the seven steps](https://github.com/sgrubas/FNES/blob/media/city_steps.gif).

### Size and time

| | heads | numbers stored | rays | `fit()` | `solve()` | total |
|---|---|---|---|---|---|---|
| A slow lens, one source | 4 | 320 | 80,745 | 0.6&nbsp;s | 6.3&nbsp;s | 6.9&nbsp;s |
| A slow lens, pairs | 4 | 560 | 26,384 | 5.0&nbsp;s | 2.0&nbsp;s | 7.0&nbsp;s |
| Marmousi, one source | 8 | 640 | 80,745 | 2.1&nbsp;s | 184&nbsp;s | 186&nbsp;s |
| Marmousi, pairs | 8 | 1,120 | 26,384 | 11&nbsp;s | 100&nbsp;s | 111&nbsp;s |
| Routes through a city, one source | 8 | 640 | 80,740 | 12&nbsp;s | 12&nbsp;s | 24&nbsp;s |
| Routes through a city, pairs | 8 | 1,120 | 18,463 | 23&nbsp;s | 14&nbsp;s | 38&nbsp;s |

On a laptop (GeForce RTX 3070, Core i7-11370H) once the kernels are compiled: the lens on the CPU, the others on the GPU. `solve()` includes the rays, the
derivatives and the amplitudes.

## Comparison with other solvers

<p align="center"><img src="/../media/comparison.png" alt="Wavefronts of all solvers over the ground truth, with two zooms at kinks of the wavefronts"></p>

| solver | mean / largest error of `T` | numbers stored | CPU | GPU |
|---|---|---|---|---|
| **FNES**, one source | 2e-13&nbsp;% / 2e-11&nbsp;% | 320 | 5.5&nbsp;s | 1.0&nbsp;s |
| **FNES**, any pair of points | 2e-13&nbsp;% / 2e-11&nbsp;% | 560 | 34&nbsp;s | 3.1&nbsp;s |
| NES-OP [1], one source | 0.096&nbsp;% / 1.7&nbsp;% | 7,856 | 217&nbsp;s | 16&nbsp;s |
| NES-TP [1], any pair of points | 0.35&nbsp;% / 4&nbsp;% | 51,108 | 54&nbsp;min | 213&nbsp;s |
| NES-DI [11], one source | 0.64&nbsp;% / 13&nbsp;% | 88,787 | 51&nbsp;s | 3.5&nbsp;s |
| Fast marching [12], 401 x 401 nodes | 0.0026&nbsp;% / 0.098&nbsp;% | 160,801 | 0.1&nbsp;s | - |
| Fast marching [12], 1601 x 1601 nodes | 0.00018&nbsp;% / 0.02&nbsp;% | 2,563,201 | 2.8&nbsp;s | - |
| Ray bending [3] | 0.09&nbsp;% / 12&nbsp;% | - | 43&nbsp;s | - |

The medium is a formula, 2 km/s plus twelve cosines in a box of 4 x 4 km (0.9 to 3.1 km/s), with the source in the middle; 30 % of the 10,200 receivers have 2 to 5
arrivals. **The ground truth is ray shooting**, which shares nothing with the solvers in the table: 10,938 rays leave the source in all directions, Hamilton's ray
equations are integrated with an 8th-order Runge-Kutta method, the rays are aimed at every receiver, and the earliest arrival is kept. Half as many rays with half
as many steps give the same `T` to 1.3e-13, and fast marching converges to it on finer grids.

The medium is smooth and FNES found every first arrival, so its errors are rounding errors here; in rough models some receivers get a [later ray](#accuracy-and-what-can-go-wrong). On the GPU, FNES takes the medium as a grid of samples, which raises its mean error to 2e-11 %.

The times are training and solution together, on one laptop, without the compilation. NES-OP and NES-TP are version 0.3 with the settings of its Marmousi notebooks. NES-DI
and ray bending are new implementations of the published methods. **None of these solvers, NES and NES-DI included, is part of this repository**, nor are the scripts of
this comparison; NES has a [repository of its own](https://github.com/sgrubas/NES). The largest errors of NES-DI are next to the source, where the first-order fast marching that it starts
from is off by up to 14 %; its size includes that table of times. The three networks are trained for 1,000 epochs (NES-DI: 200). The solvers for any pair of points
are trained for all sources and tested with this one. Fast marching is factored and of second order. Ray bending starts from the straight line: 3 % of its receivers get a later arrival, visible as spikes in the figure.

### Convergence

<p align="center"><img src="/../media/converge.png" alt="Error of the traveltime, its gradient and its Laplacian against the spacing of the grid points, for FNES and factored fast marching of second order"></p>

Median errors against ray shooting, in the same medium, at the 120 receivers that are points of every grid; `h` is the spacing of the grid, FNES solves on the CPU.

- **Velocity from its formula.** The spacing of the training points does not matter: 120 of them are enough for rounding errors, since Newton's method solves every ray after training.
- **Velocities known at the grid points only.** From `h = 0.1` on, the error of FNES falls with about `h^6` for `T`, `h^5` for its gradient and `h^4` for its Laplacian, as expected of
  the quintic interpolation between the points. The error of factored fast marching of second order falls with `h^2`; its derivatives are central differences.
- **Trained functions alone.** More training points do not help: an error of about 0.2 % in `T` is the limit of 4 heads of cubic polynomials. The accuracy comes from Newton's method.

`fit()` draws its training points at random; the regular grids are for this figure only.

## Theory

### Idea and contribution

FNES joins two principles. The neural eikonal solver NES [1] showed that **one closed-form function** can hold the traveltimes of a whole model, but its training is long,
and it is less accurate in complex models. **Ray bending** [2, 3] makes a ray stationary to nearly machine precision, but from a wrong start it ends in a later arrival.
The contribution of FNES:

1. **A global solver fused with a local one.** Global functions, trained once per model without data, propose a ray between any two points. Ray bending by Newton's method then takes it to nearly machine precision.
2. **Several smooth functions instead of one.** Behind a caustic, several branches of rays reach the same point. Where the first arrival changes from one branch to another, its
   traveltime has a kink, which no single smooth function can follow. FNES has several smooth functions, the *heads*, and the fastest of their rays counts: a minimum of
   smooth functions has such kinks. The training itself divides the branches among the heads, not one to one where there are more branches than heads.

Traveltimes and all their derivatives are in closed form: no finite differences, and no grid of traveltimes.

**Related work.** Known from earlier work are ray bending from the shortest paths through a grid [4], trained starts for Newton's method in other equations [5], several
trained starts of which the best result is kept (optimal control) [6], networks that give a path between any two points (optimal transport) [7], the mean traveltime as a training loss [8],
and rays as polynomials [9].

### Workflow

![The seven steps of FNES, from a velocity model to traveltimes, rays and amplitudes, for one source and for pairs of points, with their times](/../media/workflow.png)

The times by model are in [docs/accuracy.md](docs/accuracy.md#times). The steps in Marmousi, with one source and eight heads:

<p align="center"><img src="/../media/marmousi_steps.gif" width="70%" alt="One source, Marmousi: the seven steps of FNES, one after the other"></p>

The same for [a slow lens](https://github.com/sgrubas/FNES/blob/media/lens_steps.gif) (one source), [layers with a fault](https://github.com/sgrubas/FNES/blob/media/fault_steps.gif) (pairs) and [a
city](https://github.com/sgrubas/FNES/blob/media/city_steps.gif) (pairs).

### Key equations

The numbers 1 to 4 are those of the [diagram](#how-it-works). All equations are in [equations.pdf](https://github.com/sgrubas/FNES/blob/media/equations.pdf) (5 pages).

**Fermat's principle.** The first arrival takes the fastest path from the source $`\mathbf x_s`$ to the receiver $`\mathbf x_r`$, and its time solves the eikonal equation:

```math
T(\mathbf x_s, \mathbf x_r) = \min_{\text{paths from } \mathbf x_s \text{ to } \mathbf x_r} \int \frac{ds}{v(\mathbf x)}
\qquad \Longleftrightarrow \qquad
|\nabla T(\mathbf x)| = \frac{1}{v(\mathbf x)}, \quad T(\mathbf x_s) = 0
```

**1 Global functions.** A head is a table of weights $`\theta`$. Polynomials $`\Phi_\alpha`$ of the coordinates (cubic; quadratic for pairs in 3-D) give eight numbers $`a_j`$, and these the
heading $`h(t)`$, the angle between the ray and the straight line to the receiver at the fraction $`t`$ of the ray's length:

```math
a_j = \sum_\alpha \theta_{j\alpha} \, \Phi_\alpha(\mathbf x_s, \mathbf x_r), \qquad
h(t) = a_0 + \sum_{j=1}^{8} a_j P_j(t)
```

The heading gives the direction $`\mathbf u`$ of the ray, and its integral the points:

```math
\mathbf u(t) = \cos h(t) \, \mathbf e + \sin h(t) \, \mathbf e_\perp, \qquad
\mathbf x(t) = \mathbf x_s + \ell \int_0^t \mathbf u \, d\tau
```

$`P_j`$ are Legendre polynomials, $`\mathbf e`$ and $`\mathbf e_\perp`$ the unit vectors along and across the straight line. The angle $`a_0`$ and the ray's length $`\ell`$ are not trained: they
are computed so that the ray ends at the receiver, $`\mathbf x(1) = \mathbf x_r`$. With the heading without $`a_0`$, $`\tilde h(t) = \sum_j a_j P_j(t)`$:

```math
c = \int_0^1 \cos \tilde h \, dt, \quad s = \int_0^1 \sin \tilde h \, dt, \qquad
a_0 = - \text{atan2}(s, c), \qquad
\ell = \frac{|\mathbf x_r - \mathbf x_s|}{\sqrt{c^2 + s^2}}
```

So $`a_0`$ turns the curve until it ends on the straight line, and $`\ell`$ stretches it to the receiver. In 3-D the $`a_j`$ and $`h`$ are vectors across $`\mathbf e`$, and $`a_0`$ takes a few
Newton steps. All integrals are Gauss-Legendre sums with nodes $`t_i`$ and weights $`w_i`$, and so is the traveltime:

```math
T = \ell \sum_i \frac{w_i}{v(\mathbf x(t_i))}
```

**2 One head per branch.** No path is faster than the first arrival, so the loss is the mean time of the fastest of $`K`$ rays over $`N`$ random receivers or pairs $`q_n`$. Every head takes
Newton's steps with its gradient $`g`$ and Hessian $`H`$:

```math
F(\theta) = \frac{1}{N} \sum_{n=1}^{N} \; \min_{b = 1 \dots K} T\big(q_n; \theta^{(b)}\big) \;\to\; \min, \qquad\qquad
\theta \;\leftarrow\; \theta - \big(|H| + \mu \, \overline{|\Lambda|} \, I\big)^{-1} g
```

$`|H|`$ is $`H`$ with the absolute values of its eigenvalues $`\Lambda`$, $`\overline{|\Lambda|}`$ their mean. The damping $`\mu`$ grows until $`F`$ falls.

**3 Ray bending.** Every direction $`\mathbf u_i = \mathbf u(t_i)`$ of a proposed ray may turn by an angle $`z_i`$ of its own (two in 3-D), towards
$`\mathbf u'_i = \partial \mathbf u_i / \partial h`$. The multiplier $`\boldsymbol\lambda`$ keeps the end at the receiver:

```math
\mathcal L = T + \boldsymbol\lambda \cdot \big(\mathbf x(1) - \mathbf x_r\big), \qquad
\nabla^2 \mathcal L \; \begin{pmatrix} z \\ \delta \ell \\ \delta \boldsymbol\lambda \end{pmatrix} = - \nabla \mathcal L, \qquad
\mathbf u_i \;\leftarrow\; \cos z_i \, \mathbf u_i + \sin z_i \, \mathbf u'_i
```

The fastest finished ray counts, after a comparison with the rays of the 8 nearest queries.

**4 Derivatives** need no further rays. The slowness vector at the receiver, and the change of $`T`$ with a small change $`\delta v`$ of the velocity, are

```math
\frac{\partial T}{\partial \mathbf x_r} = \frac{\mathbf u(1)}{v(\mathbf x_r)}, \qquad
\delta T = - \ell \sum_i w_i \, \frac{\delta v(\mathbf x(t_i))}{v(\mathbf x(t_i))^2}
```

The second derivatives, and with them the spreading and the amplitudes, come out of the matrix of the last step.

### Ablation study

**Parts left out.** Mean error of `T` for 4,000 queries in one call, and the time of `solve()` on the GPU (of the heads alone: on the CPU), for models of the [gallery](#gallery) with eight heads:

<table>
<thead><tr><th></th><th>straight lines, then Newton</th><th>trained heads, no Newton</th><th>untrained heads, then Newton</th><th>trained heads, then Newton</th><th><b>trained heads, Newton, neighbours: the default</b></th><th>straight lines, Newton, neighbours</th></tr></thead>
<tbody>
<tr><td>Layers with a fault, one source</td><td>0.87&nbsp;%, 0.3&nbsp;s</td><td>0.28&nbsp;%, 0.1&nbsp;s</td><td>0.046&nbsp;%, 0.5&nbsp;s</td><td>0.0025&nbsp;%, 0.5&nbsp;s</td><td><b>0, 0.7&nbsp;s</b></td><td>2e-7&nbsp;%, 0.7&nbsp;s</td></tr>
<tr><td>Salt in 3-D, one source</td><td>0.93&nbsp;%, 0.3&nbsp;s</td><td>0.065&nbsp;%, 0.3&nbsp;s</td><td>0.026&nbsp;%, 0.7&nbsp;s</td><td>0, 0.8&nbsp;s</td><td><b>0, 0.9&nbsp;s</b></td><td>0.00017&nbsp;%, 0.6&nbsp;s</td></tr>
<tr><td>City, one source</td><td>240&nbsp;%, 0.9&nbsp;s</td><td>14&nbsp;%, 0.1&nbsp;s</td><td>70&nbsp;%, 1.0&nbsp;s</td><td>0.7&nbsp;%, 0.6&nbsp;s</td><td><b>0.0015&nbsp;%, 1.1&nbsp;s</b></td><td>0.0015&nbsp;%, 3.8&nbsp;s</td></tr>
<tr><td>Marmousi, one source</td><td>1.1&nbsp;%, 2.7&nbsp;s</td><td>0.76&nbsp;%, 0.2&nbsp;s</td><td>0.28&nbsp;%, 2.6&nbsp;s</td><td>0.18&nbsp;%, 2.4&nbsp;s</td><td><b>0.006&nbsp;%, 11&nbsp;s</b></td><td>0.004&nbsp;%, 11&nbsp;s</td></tr>
<tr><td colspan="7"></td></tr>
<tr><td>Layers with a fault, pairs</td><td>1.1&nbsp;%, 0.3&nbsp;s</td><td>0.69&nbsp;%, 0.1&nbsp;s</td><td>0.045&nbsp;%, 0.5&nbsp;s</td><td>0.016&nbsp;%, 0.5&nbsp;s</td><td><b>0.0055&nbsp;%, 0.8&nbsp;s</b></td><td>0.017&nbsp;%, 0.8&nbsp;s</td></tr>
<tr><td>Salt in 3-D, pairs</td><td>0.94&nbsp;%, 0.4&nbsp;s</td><td>0.29&nbsp;%, 0.2&nbsp;s</td><td>0.23&nbsp;%, 0.7&nbsp;s</td><td>0, 0.7&nbsp;s</td><td><b>0, 1.0&nbsp;s</b></td><td>0.0032&nbsp;%, 0.7&nbsp;s</td></tr>
<tr><td>City, pairs</td><td>180&nbsp;%, 1.0&nbsp;s</td><td>260&nbsp;%, 0.1&nbsp;s</td><td>100&nbsp;%, 1.0&nbsp;s</td><td>45&nbsp;%, 1.1&nbsp;s</td><td><b>9.3&nbsp;%, 4.2&nbsp;s</b></td><td>13&nbsp;%, 7.9&nbsp;s</td></tr>
<tr><td>Marmousi, pairs</td><td>2.4&nbsp;%, 2.7&nbsp;s</td><td>3.7&nbsp;%, 0.1&nbsp;s</td><td>0.63&nbsp;%, 2.6&nbsp;s</td><td>0.39&nbsp;%, 2.2&nbsp;s</td><td><b>0.14&nbsp;%, 7.3&nbsp;s</b></td><td>0.23&nbsp;%, 11&nbsp;s</td></tr>
</tbody>
</table>

- **The global and the local solver need each other.** Without Newton's method the errors are 4 to 110 times higher; with straight lines instead of the heads, 4 to 340 times.
- **Training** lowers the errors 1.6 to 100 times compared with the untrained heads, a fan of arcs, and to 0 in the salt.
- **Neighbours** can replace the heads for thousands of receivers of one source. The heads matter for pairs and for small calls: with 10 queries in a call, the errors were 2 to 170 times
  lower than those from straight lines.

**One smooth function or several.** Mean error of `T` by the number of heads, with Newton's method and without neighbours, and the time of `fit()`:

<table>
<thead><tr><th></th><th>1 head</th><th>4 heads</th><th>8 heads</th><th>16 heads</th></tr></thead>
<tbody>
<tr><td>Layers with a fault, one source</td><td>0.12&nbsp;%, 0.5&nbsp;s</td><td>0.034&nbsp;%, 0.4&nbsp;s</td><td>0.0025&nbsp;%, 0.9&nbsp;s</td><td>0, 1.3&nbsp;s</td></tr>
<tr><td>Salt in 3-D, one source</td><td>0.077&nbsp;%, 0.8&nbsp;s</td><td>0, 2.6&nbsp;s</td><td>0, 2.9&nbsp;s</td><td>0, 4.5&nbsp;s</td></tr>
<tr><td>City, one source</td><td>100&nbsp;%, 1.5&nbsp;s</td><td>26&nbsp;%, 4.0&nbsp;s</td><td>0.7&nbsp;%, 8.3&nbsp;s</td><td>0.23&nbsp;%, 16&nbsp;s</td></tr>
<tr><td>Marmousi, one source</td><td>0.54&nbsp;%, 0.4&nbsp;s</td><td>0.28&nbsp;%, 1.2&nbsp;s</td><td>0.18&nbsp;%, 2.1&nbsp;s</td><td>0.11&nbsp;%, 3.0&nbsp;s</td></tr>
<tr><td colspan="5"></td></tr>
<tr><td>Layers with a fault, pairs</td><td>0.28&nbsp;%, 1.6&nbsp;s</td><td>0.036&nbsp;%, 2.2&nbsp;s</td><td>0.016&nbsp;%, 3.2&nbsp;s</td><td>0.0065&nbsp;%, 6.0&nbsp;s</td></tr>
<tr><td>Salt in 3-D, pairs</td><td>0.33&nbsp;%, 4.4&nbsp;s</td><td>0, 4.5&nbsp;s</td><td>0, 6.5&nbsp;s</td><td>0, 17&nbsp;s</td></tr>
<tr><td>City, pairs</td><td>160&nbsp;%, 1.8&nbsp;s</td><td>65&nbsp;%, 7.3&nbsp;s</td><td>45&nbsp;%, 24&nbsp;s</td><td>31&nbsp;%, 77&nbsp;s</td></tr>
<tr><td>Marmousi, pairs</td><td>1.6&nbsp;%, 2.2&nbsp;s</td><td>0.64&nbsp;%, 4.8&nbsp;s</td><td>0.39&nbsp;%, 10&nbsp;s</td><td>0.29&nbsp;%, 14&nbsp;s</td></tr>
</tbody>
</table>

With eight heads instead of one the errors are 3 to 140 times lower, and in the salt they vanish.

Errors are relative to the earliest `T` of 36 runs, so they are lower bounds; 0 stands for less than 1e-8 %. Trained heads: medians of three trainings. In the city a wrong
route leads through the water, at up to 70 times the cost of a road. More in [docs/accuracy.md](docs/accuracy.md#ablation-study).

### Accuracy and what can go wrong

- **Scope.** Isotropic media and first arrivals: neither anisotropy nor later arrivals.
- **Precision of a ray.** `T` is exact to about 1e-15 for smooth formulas and to 1e-10 on grids, 1e-8 in the worst places of rough models.
- **A later ray.** `T` is always the time of a real ray, but in complex models some queries get a later one than the first arrival, and `r.converged` does not show it. With one source, `T` was
  late by 0.02 % on average in the whole Marmousi model (17 x 3.5 km); the worst receivers by 1 % in 2-D and by 5 % in random 3-D models. `neighbours=24`, `heads=16` and
  many queries close to each other in one call make this rarer.
- **Pairs** get a later ray more often: 16 % of 10,000 random pairs were late by more than 0.1 % in Marmousi, and 0.2 % with `solve(X, thorough=True)`, which is advised in rough
  models and around obstacles.
- **Kinks and caustics.** At a kink the derivatives are those of the returned ray. Amplitudes are those of ray theory: they grow without bound at caustics and at the source.
- **Memory.** `solve` takes 5 to 200 kB per receiver: a million receivers are best solved in parts.

More numbers, and a check of the gallery by fast marching [12], are in [docs/accuracy.md](docs/accuracy.md).

## Hyperparameters of FNES

<table>
<thead><tr><th>function</th><th>parameter = default</th><th></th></tr></thead>
<tbody>
<tr><td rowspan="6"><code><b>Grid</b>(V, xmin, xmax, order, bounds, extend, smooth)</code><br>A velocity model from samples on a regular grid.</td><td><code>V</code></td><td>positive velocities on a regular grid</td></tr>
<tr><td><code>xmin, xmax</code></td><td>corners of the box; the first and last samples lie on its edges</td></tr>
<tr><td><code>order&nbsp;=&nbsp;5</code></td><td>degree of the spline, 5 or 3</td></tr>
<tr><td><code>bounds&nbsp;=&nbsp;'wall'</code></td><td>what a ray meets at the edges: <code>'wall'</code>: it stays in the box; <code>'reflect'</code>: beyond the edge the model goes on as its mirror image; <code>'constant'</code>: with the velocities of the edge. One word for all edges, or by edge: <code>{'z-': 'reflect', 'x+': 'constant'}</code> (<code>-</code>: the edge at <code>xmin</code>, <code>+</code>: at <code>xmax</code>)</td></tr>
<tr><td><code>extend&nbsp;=&nbsp;'linear'</code></td><td>at walls: <code>'linear'</code> keeps the slope of the velocity up to the edge, <code>'mirror'</code> makes it 0 there</td></tr>
<tr><td><code>smooth&nbsp;=&nbsp;'auto'</code></td><td><code>False</code>: the spline passes through the samples; <code>True</code>: they are smoothed over about one sample, so that it does not overshoot at jumps (layers, salt, topography); <code>'auto'</code>: <code>True</code>, with a warning, if <code>V</code> jumps too sharply, else <code>False</code></td></tr>
<tr><td rowspan="5"><code><b>Grid.from_axes</b>(axes, V, n, method, nmax, ...)</code><br>A <code>Grid</code> from samples with uneven spacing along the axes.</td><td><code>axes, V</code></td><td>increasing coordinates of the samples, one array per axis; their velocities, <code>V[i, j]</code> at (<code>x[i]</code>, <code>z[j]</code>)</td></tr>
<tr><td><code>n&nbsp;=&nbsp;None</code></td><td>samples per axis of the regular grid, one number or one per axis; by default from the smallest spacing</td></tr>
<tr><td><code>method&nbsp;=&nbsp;'cubic'</code></td><td>resampling: <code>'cubic'</code>, <code>'quintic'</code>, <code>'linear'</code> or <code>'pchip'</code> (no overshoot; taken instead of a spline if <code>V</code> jumps too sharply)</td></tr>
<tr><td><code>nmax&nbsp;=&nbsp;None</code></td><td>the most samples per axis that the default of <code>n</code> takes: 4097 in 2-D, 401 in 3-D</td></tr>
<tr><td><code>order, bounds, extend, smooth</code></td><td>as for <code>Grid</code></td></tr>
<tr><td rowspan="7"><code><b>Grid.from_points</b>(P, values, n, method, xmin, xmax, nmax, smoothing, ...)</code><br>A <code>Grid</code> from scattered samples.</td><td><code>P, values</code></td><td>scattered points (N, 2) or (N, 3); their velocities (N,)</td></tr>
<tr><td><code>n&nbsp;=&nbsp;None</code></td><td>as for <code>from_axes</code>; by default twice the points per axis</td></tr>
<tr><td><code>method&nbsp;=&nbsp;'linear'</code></td><td>resampling: <code>'linear'</code>, <code>'cubic'</code> (2-D only) or <code>'rbf'</code> (the smoothest)</td></tr>
<tr><td><code>xmin,&nbsp;xmax&nbsp;=&nbsp;None</code></td><td>the box, by default the smallest around the points</td></tr>
<tr><td><code>nmax&nbsp;=&nbsp;None</code></td><td>as for <code>from_axes</code></td></tr>
<tr><td><code>smoothing&nbsp;=&nbsp;0</code></td><td>with <code>'rbf'</code>: above 0 for noisy samples</td></tr>
<tr><td><code>order, bounds, extend, smooth</code></td><td>as for <code>Grid</code></td></tr>
<tr><td rowspan="4"><code><b>Formula</b>(expr, xmin, xmax, params, bounds)</code><br>A velocity model from an analytic formula.</td><td><code>expr</code></td><td>the formula, a string in <code>x</code>, <code>z</code> or <code>x</code>, <code>y</code>, <code>z</code>, with numbers, <code>pi</code>, <code>+ - * / **</code> (or <code>^</code>), the functions <code>exp log sqrt sin cos tan sinh cosh tanh atan atan2</code>, and <code>step(u, w)</code>, a smooth step from 0 to 1 at u = 0 of width w</td></tr>
<tr><td><code>xmin, xmax</code></td><td>corners of the box</td></tr>
<tr><td><code>params&nbsp;=&nbsp;None</code></td><td>the values of the formula's parameters; <code>r.frechet()</code> gives the derivatives of <code>T</code> with respect to them</td></tr>
<tr><td><code>bounds&nbsp;=&nbsp;'none'</code></td><td>what a ray meets at the edges: <code>'none'</code>: it may leave the box, where the formula goes on; <code>'wall'</code>: it stays in the box. One word for all edges, or by edge as for <code>Grid</code></td></tr>
<tr><td rowspan="3"><code><b>FNES</b>(heads, degree, numbers)</code><br>The solver, for one source or for pairs of points.</td><td><code>heads&nbsp;=&nbsp;1,&nbsp;4&nbsp;or&nbsp;8</code></td><td>candidate rays per query; by default more for models that focus rays more strongly</td></tr>
<tr><td><code>degree&nbsp;=&nbsp;3</code></td><td>degree of the polynomials (2 for pairs in 3-D); 5 lowered the errors of pairs in complex 2-D models, in 2 to 4 times the training time</td></tr>
<tr><td><code>numbers&nbsp;=&nbsp;8</code></td><td>how many numbers describe the heading of a ray</td></tr>
<tr><td rowspan="7"><code><b>FNES.fit</b>(n_train, iters, stop, max_runtime, seed, progress, device)</code><br>Trains the heads for the velocity model.</td><td><code>n_train&nbsp;=&nbsp;4000</code></td><td>random training receivers; for pairs 16000</td></tr>
<tr><td><code>iters&nbsp;=&nbsp;300</code></td><td>the most iterations of the training</td></tr>
<tr><td><code>stop&nbsp;=&nbsp;1e-4</code></td><td>the training ends when 10 iterations lower the mean traveltime by less than <code>stop</code> of it</td></tr>
<tr><td><code>max_runtime&nbsp;=&nbsp;900</code></td><td>the most seconds of the training</td></tr>
<tr><td><code>seed&nbsp;=&nbsp;0</code></td><td>seed of the random queries</td></tr>
<tr><td><code>progress&nbsp;=&nbsp;True</code></td><td>progress bar</td></tr>
<tr><td><code>device&nbsp;=&nbsp;'auto'</code></td><td>the GPU if there is one (grids only), else the CPU</td></tr>
<tr><td rowspan="7"><code><b>FNES.solve</b>(paths, neighbours, thorough, steps, window, tol, device)</code><br>Finds the first arrivals at given receivers or pairs.</td><td><code>paths&nbsp;=&nbsp;True</code></td><td>keep the rays, 2 to 10 kB each, in rough models up to 50</td></tr>
<tr><td><code>neighbours&nbsp;=&nbsp;8</code></td><td>every ray is compared with those of so many nearest queries (8: the 3 x 3 block around a receiver on a square 2-D grid; 24 if thorough); 0: every query on its own</td></tr>
<tr><td><code>thorough&nbsp;=&nbsp;False</code></td><td>for pairs: more starts, from pieces of other pairs' rays and from bent copies of its own ray</td></tr>
<tr><td><code>steps&nbsp;=&nbsp;4</code></td><td>Newton's steps of every candidate ray</td></tr>
<tr><td><code>window&nbsp;=&nbsp;0.01</code></td><td>the candidates within this fraction of the best one are then finished</td></tr>
<tr><td><code>tol&nbsp;=&nbsp;1e-14</code></td><td>how fine the sections of a ray are; 1e-8 is faster and changed <code>T</code> by up to 2e-6</td></tr>
<tr><td><code>device&nbsp;=&nbsp;'auto'</code></td><td>the GPU if there is one (grids only, from 1000 queries on, 300 if thorough), else the CPU</td></tr>
</tbody>
</table>

## Citation and license

There is no research article on FNES yet, and no definite date for its publication. Until then, the software on Zenodo is the reference to cite:
https://doi.org/10.5281/zenodo.25817705 (all versions). Its BibTeX entry is in [CITATION.bib](CITATION.bib). FNES grew out of the neural eikonal solver [NES](https://github.com/sgrubas/NES), whose paper is [1].

Claude, the AI model of Anthropic, is a co-author of the commits and of the numerical tests. MIT license.

## References

1. S. Grubas, A. Duchkov, G. Loginov (2023). Neural Eikonal solver: Improving accuracy of physics-informed neural networks for solving eikonal equation
   in case of caustics. *Journal of Computational Physics* 474, 111789. https://doi.org/10.1016/j.jcp.2022.111789
2. B. R. Julian, D. Gubbins (1977). Three-dimensional seismic ray tracing. *Journal of Geophysics* 43, 95-113.
3. J. Um, C. Thurber (1987). A fast algorithm for two-point seismic ray tracing. *Bulletin of the Seismological Society of America* 77(3), 972-986.
   https://doi.org/10.1785/BSSA0770030972
4. H. J. A. Van Avendonk, A. J. Harding, J. A. Orcutt, W. S. Holbrook (2001). Hybrid shortest path and ray bending method for traveltime and raypath
   calculations. *Geophysics* 66(2), 648-653. https://doi.org/10.1190/1.1444955
5. J. Huang, H. Wang, H. Yang (2020). Int-Deep: A deep learning initialized iterative method for nonlinear problems. *Journal of Computational
   Physics* 419, 109675. https://doi.org/10.1016/j.jcp.2020.109675
6. E. Sharony, H. Yang, T. Che, M. Pavone, S. Mannor, P. Karkus (2024). Learning multiple initial solutions to optimization problems. arXiv:2411.02158.
   https://arxiv.org/abs/2411.02158
7. A.-A. Pooladian, C. Domingo-Enrich, R. T. Q. Chen, B. Amos (2024). Neural optimal transport with Lagrangian costs. *Proceedings of the 40th Conference on
   Uncertainty in Artificial Intelligence*, PMLR 244. https://proceedings.mlr.press/v244/pooladian24a.html
8. J. Cheng, T. Lin, Q. Li, Z. Shen (2024). Rate of approximation by flows: A case study on the eikonal equation. Submitted to ICLR 2025, withdrawn.
   https://openreview.net/forum?id=e9iRAkEJQ1
9. V. Grechka, G. A. McMechan (1996). 3-D two-point ray tracing for heterogeneous, weakly transversely isotropic media. *Geophysics* 61(6), 1883-1894.
   https://doi.org/10.1190/1.1444103
10. G. S. Martin, R. Wiley, K. J. Marfurt (2006). Marmousi2: An elastic upgrade for Marmousi. *The Leading Edge* 25(2), 156-166.
    https://doi.org/10.1190/1.2172306
11. Y. Ye, H. Liang, J. Sun, X. Chen (2025). Distance-informed neural eikonal solver for reactive dynamic user-equilibrium of macroscopic continuum
    traffic flow model. *IEEE Transactions on Intelligent Transportation Systems* 26(6), 8162. https://doi.org/10.1109/TITS.2025.3543972
12. E. Treister, E. Haber (2016). A fast marching algorithm for the factored eikonal equation. *Journal of Computational Physics* 324, 210-225.
    https://doi.org/10.1016/j.jcp.2016.08.012
