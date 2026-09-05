# data/

`cleaned_data.npz` is what every script reads (see `analysis/common.load_cohort`):

| key | type, shape | meaning |
|---|---|---|
| `G` | float (N, 5) | glycemia in mg/dL at 0, 30, 60, 90, 120 min |
| `I` | float (N, 5) | insulinemia in uU/mL at the same times |
| `normal_primary` | bool (N,) | clinical normality by the criterion of Sec. V (`common.clinically_normal`) |
| `t` | float (5,) | the grid, minutes |

The file shipped here is a sample provided by the authors, or, if absent, the
synthetic cohort written by `make_sample_data.py`. Neither reproduces the numbers
of the paper; the full cohort is available from the corresponding authors upon
reasonable request.
