# Experiments

Code to reproduce the paper's experiments. The library itself (`SCHull/`) does
not depend on anything here.

| folder | paper | builder |
|---|---|---|
| [`molecules/`](molecules) | MD17 (Table 3) | `SCHull().get_schull` (legacy) or `SCHullTransform` |
| [`proteins/`](proteins) | Fold, Reaction, LBA (Tables 4-5) | `SCHull().get_schull_unit` (legacy) |

The legacy builders are verbatim copies of the code used for the paper, so the
preprocessed graphs are the same as in the paper. Note that the `*CHA` models in
`SCHull.models` compute their frame and torsion angles differently from the
code used for the paper (see the CHANGELOG, 0.3.0). Their results will
therefore differ a little from the published numbers.
