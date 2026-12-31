# Accuracy, and what can go wrong

- **Precision of a ray.** For smooth formulas `T` is exact to rounding, about 1e-15; for formulas with a sharp `step` to about 1e-9, and where the step is
  thinner than about 1/5000 of the box some rays do not converge. On a grid `T` is the integral of `1 / v` along the ray to about 1e-10 of `T`, and to
  1e-8 in the worst places of rough models, since a spline's high derivatives jump at the samples.
- **A later ray.** `T` is always the time of a real ray, but in a complex model some receivers get a later one than the first arrival. Against the
  fastest times known (of all runs, and along the rays of fast marching as [below](#how-the-gallery-was-checked)) and averaged over
  4,000 receivers, `T` was late by less than 0.001 % in a model with faults and by 0.02 % in the whole Marmousi model (17 x 3.5 km, of which the gallery shows 7 km), and not at all in simple models; but the worst
  receivers were late by 1 % in 2-D and by 5 % in random 3-D models, and `r.converged` does not show that. Pairs of points
  are late more often, and by more (*pairs in rough models* below). `neighbours=24` lowers the averages by another 1.3 to 6 times, and takes about twice as
  long. More heads (`heads=16`) help too.
- **Few receivers.** The comparison with neighbours needs many receivers in one call, close to each other: with only 200, the averages above were up to
  about 10 times higher. A few receivers are best solved together with a grid of others. This holds for pairs too: across an obstacle, pairs with
  scattered sources can keep the way through it, and only a grid of receivers from the same source showed the
  way around. A receiver's `T` can depend a little on which other receivers are in the call.
- **Pairs in rough models.** `solve(X, thorough=True)` looks further: every pair starts again from pieces of other pairs' rays and from bent copies of its own ray
  ([equations](https://github.com/sgrubas/FNES/blob/media/equations.pdf), part 3), until nothing changes. For 10,000 random pairs, in calls of 2,000 or all in one, with `T` compared to the earliest of all runs (so that
  the errors are lower bounds) and the times of one call on a [laptop](#times):

  | default / thorough | pairs in a call | mean error of `T` | late by more than 0.1 % | worst | GPU | CPU |
  |---|---|---|---|---|---|---|
  | Layers with a fault | 2,000 | 0.005 % / 0 | 0.5 % / 0 | 7 % / 0 | 0.6 / 2.1 s | |
  | | 10,000 | 0.003 % / 0 | 0.4 % / 0 | 3 % / 0 | 1.5 / 9 s | 4 / 35 s |
  | Marmousi | 2,000 | 0.18 % / 0.02 % | 21 % / 3 % | 12 % / 3 % | 4.9 / 8.2 s | |
  | | 10,000 | 0.11 % / 0.0007 % | 16 % / 0.2 % | 9 % / 1 % | 16 / 41 s | 27 / 199 s |
  | Routes through a city | 2,000 | 12 % / 2 % | 10 % / 2 % | 18 / 5 times as long | 3.0 / 5.2 s | |
  | | 10,000 | 1.6 % / 0.12 % | 1.3 % / 0.1 % | 5 / 3.5 times as long | 7 / 22 s | 10 / 80 s |
  | Salt in 3-D | 10,000 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 18 s | 5 / 65 s |

  In calls of 2,000 pairs it was also faster and missed less than `neighbours=24` in Marmousi and in the city.
  It also helps when only a few pairs are asked for: a single pair in a call was late (by more than 0.01 %) in 17 % of the cases with the faults, 27 % around a skull and 46 % in
  Marmousi, and with `thorough=True` in 2 %, 3 % and 25 %. What it can miss are short pairs on two sides of an obstacle, when many of them are in the call and the rays of all their
  neighbours go through it: in the city 0.3 % of 18,000 pairs, up to 5 times as long; `neighbours=48` left two of these 59.
- **Many receivers.** While `solve` works, a receiver takes about 5 kB of memory in a smooth 2-D model, but up to 200 kB in one as rough as Marmousi:
  a million of them are best solved in parts, each a region of its own. `solve(X, neighbours=0)`
  leaves the comparison out: it is 1.1 to 5 times as fast (most in rough models), but `T` was then late by 0.02 % in the faults and
  by 0.3 % in Marmousi, and single receivers by up to 8 %. With `paths=False` as well it needs almost no memory.
- **Rays along the edge.** The default `'wall'` is steep but not infinitely so: a ray that runs along an edge goes up to about half a sample beyond it
  (with a formula: about a thousandth of the box), which makes `T` late by up to about 0.02 %, or 0.2 % in rough models and formulas.
- **Where the first arrival changes** from one ray to another, `T` has a kink: the derivatives are those of the ray that is returned.
- `r.converged` tells which rays reached the tolerance. Everything is `nan` for points outside the model.
- **Amplitudes** are those of ray theory for a point source of unit strength and a constant density: in a constant velocity the spreading is the distance
  `d`, the amplitude `1 / d` in 3-D and `1 / sqrt(d)` in 2-D. The amplitude is the same in both directions in 3-D; in 2-D `amplitude * sqrt(v_s)`
  is, with the velocity `v_s` at the source. They grow without bound at caustics and at the source. On a grid, amplitudes more than about 40 dB below those
  in a constant velocity are noisy. The stronger ones changed by less than 0.6 dB for 99 % of the receivers of three 2-D models, Marmousi among them, with a tolerance 100 times
  smaller than the default.

## How the gallery was checked

The models are those of the [gallery](https://github.com/sgrubas/FNES/tree/media). With velocity growing linearly the traveltime has a closed form: FNES agrees with it to about 1e-15 of `T`, at every
point of the map. The other models have none, and were solved by fast marching too, factored and of second order [[12]](../README.md#references), on grids two to four times as fine as
the samples. Marching takes differences of `T` on its grid and has an error of its own: halving the cells changed its times by up to 0.01 % in the lens,
0.02 % in the fault, 0.1 % in Marmousi, 0.3 % in the salt and 1 % in the city. That cannot measure how precise an FNES ray is, but it can show whether the
ray is a later arrival:

- Against marching's times, FNES was later by at most 0.01 % in the lens and the city, 0.03 % in the fault, 0.3 % in the salt and 0.4 % in Marmousi (all
  points of the maps but those next to the source). Part of that is marching's error.
- Marching's rays give a sharper test: `T` along such a ray, integrated through the same model as in FNES, is the time of a real path, and close to the
  fastest path it changes only with the square of the path's error. An FNES time above it is late. Among the rays shown there was none; on the maps only 21
  of the 80,295 points in Marmousi were late by more than 0.01 %, 4 of them by 0.1 to 0.4 %. (In the salt a random 20,000 points were compared, and all
  others where marching was earlier by more than 0.02 %.) The test sees one side only: at a few points marching's own ray was the later one, by up to 8 %,
  and there only the first comparison counts.

The rays between pairs of points were solved together with many other pairs around them. The city shows why (see *few receivers* above): some pairs that face each other across the river first got a route through the water, up to 2.9 times as
expensive as the one over the bridge. A grid of receivers from the same source in the same call corrected them.

## Ablation study

The tables of the [README](../README.md#ablation-study) give mean errors; this one gives the share of the 4,000 queries whose `T` was late by more than 0.1 %. All starts are followed by
Newton's method:

<table>
<thead><tr><th></th><th>straight lines</th><th>8 untrained heads</th><th>1 head</th><th>4 heads</th><th>8 heads</th><th>16 heads</th><th>straight lines, neighbours</th><th>8 heads, neighbours</th></tr></thead>
<tbody>
<tr><td>Layers with a fault, one source</td><td>29&nbsp;%</td><td>6.1&nbsp;%</td><td>13&nbsp;%</td><td>5.5&nbsp;%</td><td>0.92&nbsp;%</td><td>0</td><td>0</td><td>0</td></tr>
<tr><td>Salt in 3-D, one source</td><td>16&nbsp;%</td><td>0.65&nbsp;%</td><td>3.8&nbsp;%</td><td>0</td><td>0</td><td>0</td><td>0.025&nbsp;%</td><td>0</td></tr>
<tr><td>City, one source</td><td>58&nbsp;%</td><td>46&nbsp;%</td><td>58&nbsp;%</td><td>26&nbsp;%</td><td>7&nbsp;%</td><td>4.4&nbsp;%</td><td>0.025&nbsp;%</td><td>0.025&nbsp;%</td></tr>
<tr><td>Marmousi, one source</td><td>49&nbsp;%</td><td>38&nbsp;%</td><td>45&nbsp;%</td><td>38&nbsp;%</td><td>33&nbsp;%</td><td>29&nbsp;%</td><td>0.6&nbsp;%</td><td>1.1&nbsp;%</td></tr>
<tr><td colspan="9"></td></tr>
<tr><td>Layers with a fault, pairs</td><td>20&nbsp;%</td><td>2&nbsp;%</td><td>10&nbsp;%</td><td>1.9&nbsp;%</td><td>0.95&nbsp;%</td><td>0.47&nbsp;%</td><td>1.5&nbsp;%</td><td>0.45&nbsp;%</td></tr>
<tr><td>Salt in 3-D, pairs</td><td>14&nbsp;%</td><td>5&nbsp;%</td><td>8&nbsp;%</td><td>0</td><td>0</td><td>0</td><td>0.25&nbsp;%</td><td>0</td></tr>
<tr><td>City, pairs</td><td>49&nbsp;%</td><td>42&nbsp;%</td><td>54&nbsp;%</td><td>39&nbsp;%</td><td>32&nbsp;%</td><td>26&nbsp;%</td><td>13&nbsp;%</td><td>10&nbsp;%</td></tr>
<tr><td>Marmousi, pairs</td><td>55&nbsp;%</td><td>37&nbsp;%</td><td>50&nbsp;%</td><td>37&nbsp;%</td><td>32&nbsp;%</td><td>27&nbsp;%</td><td>24&nbsp;%</td><td>19&nbsp;%</td></tr>
</tbody>
</table>

With few queries in a call the neighbours help less, and the start counts. For 1,000 of the queries in calls of 10, with the default `neighbours=8`, the mean error of `T` and the share
late by more than 0.1 % were:

<table>
<thead><tr><th></th><th>straight lines</th><th>8 untrained heads</th><th>1 head</th><th>8 heads</th></tr></thead>
<tbody>
<tr><td>Layers with a fault, one source</td><td>0.21&nbsp;% / 16&nbsp;%</td><td>0.024&nbsp;% / 3.8&nbsp;%</td><td>0.06&nbsp;% / 7&nbsp;%</td><td>0.0013&nbsp;% / 0.4&nbsp;%</td></tr>
<tr><td>Salt in 3-D, one source</td><td>0.63&nbsp;% / 13&nbsp;%</td><td>0.029&nbsp;% / 0.6&nbsp;%</td><td>0.068&nbsp;% / 3.5&nbsp;%</td><td>0 / 0</td></tr>
<tr><td>City, one source</td><td>92&nbsp;% / 47&nbsp;%</td><td>62&nbsp;% / 42&nbsp;%</td><td>73&nbsp;% / 48&nbsp;%</td><td>1.1&nbsp;% / 8.8&nbsp;%</td></tr>
<tr><td>Marmousi, one source</td><td>0.62&nbsp;% / 40&nbsp;%</td><td>0.25&nbsp;% / 36&nbsp;%</td><td>0.4&nbsp;% / 38&nbsp;%</td><td>0.18&nbsp;% / 32&nbsp;%</td></tr>
<tr><td colspan="5"></td></tr>
<tr><td>Layers with a fault, pairs</td><td>0.22&nbsp;% / 7.3&nbsp;%</td><td>0.02&nbsp;% / 1.2&nbsp;%</td><td>0.073&nbsp;% / 3.7&nbsp;%</td><td>0.0046&nbsp;% / 0.4&nbsp;%</td></tr>
<tr><td>Salt in 3-D, pairs</td><td>0.52&nbsp;% / 8.9&nbsp;%</td><td>0.12&nbsp;% / 2.6&nbsp;%</td><td>0.2&nbsp;% / 4.6&nbsp;%</td><td>0 / 0</td></tr>
<tr><td>City, pairs</td><td>78&nbsp;% / 37&nbsp;%</td><td>65&nbsp;% / 36&nbsp;%</td><td>67&nbsp;% / 37&nbsp;%</td><td>41&nbsp;% / 28&nbsp;%</td></tr>
<tr><td>Marmousi, pairs</td><td>1.2&nbsp;% / 42&nbsp;%</td><td>0.45&nbsp;% / 32&nbsp;%</td><td>0.86&nbsp;% / 38&nbsp;%</td><td>0.31&nbsp;% / 29&nbsp;%</td></tr>
</tbody>
</table>

- Errors are relative to the earliest `T` of all runs of a query: 36 of all 4,000 at once, among them two with 24 neighbours (for pairs with `thorough=True`), and those in calls of 10, which were
  earlier at only one of 8,000 queries.
- In the first table, trained heads are medians of three trainings on different random queries. For eight heads without neighbours, the largest mean error of the three was 1.1 to 6 times the smallest. One
  of the three trainings with 16 heads left 0.7 % of the queries late in the layers with a fault, the other two none. The second table is from one training.
- A single head starts from an arc bent to one side. Started from the arc in the middle of a fan, its errors were between 10 % lower and 1.4 times higher.

## Times

Seconds on a laptop (GeForce RTX 3070, Core i7-11370H), GPU / CPU, with the default settings and once the kernels are compiled; `solve()` is for
10,000 random receivers or pairs, with the derivatives and the comparison with neighbours. The totals include the velocity model, the points of the rays and the amplitudes.
Formulas run on the CPU only.

| | `fit()` | `solve()` | **total** | `fit()`, pairs | `solve()`, pairs | **total**, pairs |
|---|---|---|---|---|---|---|
| Layers with a fault | 0.8&nbsp;/&nbsp;14 | 1.4&nbsp;/&nbsp;3.4 | 2.3&nbsp;/&nbsp;18 | 3.8&nbsp;/&nbsp;40 | 1.4&nbsp;/&nbsp;3.9 | 5.3&nbsp;/&nbsp;44 |
| Marmousi | 2.0&nbsp;/&nbsp;26 | 19&nbsp;/&nbsp;33 | 21&nbsp;/&nbsp;59 | 12&nbsp;/&nbsp;80 | 16&nbsp;/&nbsp;27 | 28&nbsp;/&nbsp;107 |
| Routes through a city | 5.3&nbsp;/&nbsp;74 | 1.6&nbsp;/&nbsp;3.1 | 6.9&nbsp;/&nbsp;77 | 20&nbsp;/&nbsp;203 | 7.7&nbsp;/&nbsp;9.5 | 28&nbsp;/&nbsp;212 |
| Salt in 3-D | 3.1&nbsp;/&nbsp;22 | 2.0&nbsp;/&nbsp;4.8 | 5.3&nbsp;/&nbsp;27 | 5.5&nbsp;/&nbsp;30 | 2.0&nbsp;/&nbsp;5.1 | 7.7&nbsp;/&nbsp;36 |
| **Average** | 2.8&nbsp;/&nbsp;34 | 6.0&nbsp;/&nbsp;11 | **8.9&nbsp;/&nbsp;45** | 10&nbsp;/&nbsp;88 | 6.8&nbsp;/&nbsp;11 | **17&nbsp;/&nbsp;100** |

## Number of training steps

Training ends when it gains nothing more, and in a hard model the last digits of the arithmetic decide when that is: in the city the GPU took 134 steps,
but 300 when the CPU, which computes the start, used one thread instead of all. After `solve()` the times of 10,000 receivers were the same, to 1e-9.
