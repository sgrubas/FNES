# FNES: gallery

This branch holds the pictures and animations of [FNES](https://github.com/sgrubas/FNES), and its [equations](equations.pdf).

Three more models, solved like those on the [front page](https://github.com/sgrubas/FNES#gallery): for one source and for pairs of points, with the default settings but `neighbours=24`. The still
pictures show wavefronts, rays and amplitudes; where an amplitude map is white, there is a ray, but its amplitude is below the scale.

## Velocity growing with depth

`fnes.Formula('v0 + g * z', (0, 0), (10, 5), params=dict(v0=1.5, g=0.6))`. The rays are arcs of circles.

![Velocity growing with depth: wavefronts, rays, amplitude, and rays between pairs of points](gradient.png)

Animation: [the ray while the receiver moves, and while both ends move](gradient_move.gif).

## Layers with a fault

Six layers of 1.8 to 4.6 km/s, displaced by 350 m, on a grid of 481 x 241 samples. The rays bend at the layers and run along the fast ones.

![Layers with a fault: wavefronts, rays, amplitude, and rays between pairs of points](fault.png)

Animation: [the ray while the receiver moves, and while both ends move](fault_move.gif), [the seven steps](fault_steps.gif).

## Salt in 3-D

An ellipsoid of 4.5 km/s in sediments of 1.8 to 3 km/s, on a grid of 81 x 81 x 49 samples. The rays make a detour through the fast salt.

![Salt in 3-D: wavefronts, rays, amplitude, and rays between pairs of points](salt3.png)

Animation: [the ray while the receiver moves, and while both ends move](salt3_move.gif).

## All animations

| | the ray while its ends move | the seven steps of FNES |
|---|---|---|
| Velocity growing with depth | [gradient_move.gif](gradient_move.gif) |  |
| A slow lens | [lens_move.gif](lens_move.gif) | [lens_steps.gif](lens_steps.gif), one source |
| Layers with a fault | [fault_move.gif](fault_move.gif) | [fault_steps.gif](fault_steps.gif), pairs of points |
| Marmousi | [marmousi_move.gif](marmousi_move.gif) | [marmousi_steps.gif](marmousi_steps.gif), one source |
| Routes through a city | [city_move.gif](city_move.gif) | [city_steps.gif](city_steps.gif), pairs of points |
| Salt in 3-D | [salt3_move.gif](salt3_move.gif) |  |

## Size and time

| | heads | numbers stored | rays | `fit()` | `solve()` | total |
|---|---|---|---|---|---|---|
| Velocity growing with depth, one source | 1 | 80 | 80,727 | 0.2&nbsp;s | 4.4&nbsp;s | 4.7&nbsp;s |
| Velocity growing with depth, pairs | 1 | 140 | 26,384 | 1.1&nbsp;s | 1.5&nbsp;s | 2.6&nbsp;s |
| A slow lens, one source | 4 | 320 | 80,745 | 0.6&nbsp;s | 6.3&nbsp;s | 6.9&nbsp;s |
| A slow lens, pairs | 4 | 560 | 26,384 | 5.0&nbsp;s | 2.0&nbsp;s | 7.0&nbsp;s |
| Layers with a fault, one source | 8 | 640 | 80,745 | 1.3&nbsp;s | 9.9&nbsp;s | 11&nbsp;s |
| Layers with a fault, pairs | 8 | 1,120 | 26,384 | 3.8&nbsp;s | 5.7&nbsp;s | 9.5&nbsp;s |
| Marmousi, one source | 8 | 640 | 80,745 | 2.1&nbsp;s | 184&nbsp;s | 186&nbsp;s |
| Marmousi, pairs | 8 | 1,120 | 26,384 | 11&nbsp;s | 100&nbsp;s | 111&nbsp;s |
| Routes through a city, one source | 8 | 640 | 80,740 | 12&nbsp;s | 12&nbsp;s | 24&nbsp;s |
| Routes through a city, pairs | 8 | 1,120 | 18,463 | 23&nbsp;s | 14&nbsp;s | 38&nbsp;s |
| Salt in 3-D, one source | 8 | 3,840 | 137,801 | 3.4&nbsp;s | 25&nbsp;s | 29&nbsp;s |
| Salt in 3-D, pairs | 8 | 2,688 | 26,384 | 5.7&nbsp;s | 6.9&nbsp;s | 13&nbsp;s |

Times on a laptop (GeForce RTX 3070, Core i7-11370H) once the kernels are compiled: the first two models on the CPU, where formulas run, the others on the GPU. `solve()` includes the
rays, the derivatives and the amplitudes. How the traveltimes were checked is described in [accuracy.md](https://github.com/sgrubas/FNES/blob/main/docs/accuracy.md#how-the-gallery-was-checked).
