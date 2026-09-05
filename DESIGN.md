```text
┌──────────────────────────────┐
│        src/stsclust/         │
│                              │
│   Core STS implementation    │
│   distance.py                │
│   cluster.py                 │
│   validation.py              │
│   ...                        │
└───────────────▲──────────────┘
                │
                │ USES
                │
┌───────────────┴──────────────┐
│          analysis/           │
│                              │
│   Paper analysis scripts     │
│   00_build_cohort.py         │
│   01_cluster_cohort.py       │
│   02_baselines.py            │
│   ...                        │
└───────────────┬──────────────┘
                │
                │ GENERATES
                ▼
┌──────────────────────────────┐
│           results/           │
│                              │
│   intermediate/              │
│   tables/                    │
│   figures/                   │
│       paper/                 │
└───────────────┬──────────────┘
                │
                │ REPRODUCES
                ▼
┌──────────────────────────────┐
│            PAPER             │
│                              │
│   Figure X → Section Y       │
│   Table X  → Section Y       │
│   Result X → Section Y       │
└──────────────────────────────┘