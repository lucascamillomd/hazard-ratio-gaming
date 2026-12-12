# How to more than double your aging clock's hazard ratio

Code for a study of how simple score transformations inflate an aging clock's
age-adjusted mortality hazard ratio (HR) per standard deviation. We studied 22 clocks in
44 clock-cohort-endpoint settings: 32 are analysed here, and a co-author analysed the
other 12 in MESA under controlled access.

- Applying an increasing logarithmic transformation 50 times raised the HR by a median
  factor of 15.5, and by as much as 40,700, without changing any participant's rank.
- Blending the standardized score with age, at 99% weight on age, raised the HR by more
  than 10<sup>64</sup>-fold without changing the Wald P value.
- An HR estimated from each participant's score percentile among people of the same age
  was unchanged by blending and changed by at most 3.24% under the transformation.

## Robust transform

With Python 3.11 and [uv](https://docs.astral.sh/uv/), run `uv sync --locked` in
the repository, then paste this example into `uv run python`. Replace the simulated
arrays with one finite age and score per participant, in the same order.

```python
import numpy as np
from hrgaming.configuration import load_analysis
from hrgaming.core.robust_hr_transform import robust_transform

rng = np.random.default_rng(42)
age = rng.uniform(40, 85, 300)
score = age + rng.normal(0, 5, age.size)

z = robust_transform(score, age, config=load_analysis().robust_hr)
print(z[:5])
```

The [transform](src/hrgaming/core/robust_hr_transform.py) fits 39 score quantiles
as quadratic functions of age, so it needs at least three distinct ages. It maps
each score to its estimated percentile `u` at that age and returns
`z = sqrt(12) * (u - 0.5)`. For the robust HR, fit a Cox model with `z`, age and
age squared. Report the HR per unit of `z` without standardizing it again.

## Tests and cohort scoring

These commands also require Make and the Arial font.

```bash
make setup         # create the environment
make test          # run the test suite
make env-scoring   # install the scoring dependencies
make heavy         # download the public cohorts and score every clock (needs network access)
```

`make help` lists every target. The cohorts, their sources and terms of use are listed
in [config/datasets.yaml](config/datasets.yaml). MESA results enter only as aggregate
tables, and this repository holds no MESA participant-level data.

The code is released under the [MIT licence](LICENSE).
