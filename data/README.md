# data/

`cleaned_data.npz` is the input file used by the
replication pipeline (see `analysis/common.load_cohort`):

| key | type, shape | meaning |
|---|---|---|
| `G` | float (N, 5) | Glycemia in mg/dL at 0, 30, 60, 90, 120 min |
| `I` | float (N, 5) | Insulinemia in uU/mL at the same times |
| `normal_primary` | bool (N,) | Clinical normality according to the manuscript criterion (`common.clinically_normal`) |
| `t` | float (5,) | Sampling grid in minutes |

## Synthetic data

A synthetic cohort can be generated from the repository
root using:

    python data/make_sample_data.py

The synthetic dataset follows the expected input format
and allows users to execute and validate the complete
computational workflow.

Synthetic data are not intended to reproduce the exact
numerical results reported in the manuscript.

## Clinical data availability

The original clinical cohort is not publicly available
due to privacy, confidentiality, and data access
restrictions.

No original patient-level clinical data are distributed
with this repository.

The scientific results, tables, and figures obtained
from the full clinical cohort are reported in the
associated manuscript:

https://doi.org/10.48550/arXiv.2611.33623

## Licensing

The public software and research material licenses
do not extend to restricted clinical datasets.

See the repository-level LICENSE file for details.