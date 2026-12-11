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

## Usage

Requires Python 3.11, [uv](https://docs.astral.sh/uv/), Make and the Arial font.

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
