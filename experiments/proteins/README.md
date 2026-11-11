# Protein experiments (Fold, Reaction, LBA)

This is the code behind the protein results of the paper (Tables 4-5). It was
previously published separately as
[Utah-Math-Data-Science/SCHull4Science](https://github.com/Utah-Math-Data-Science/SCHull4Science)
and is included here unchanged, except that the datasets build the SCHull
graph with `SCHull().get_schull_unit(...)`. That function is a verbatim copy of
the builder used for the paper, so preprocessing gives the same graphs.

The models (ProNet, GVP-GNN, SEGNN, MACE) follow Sec. 3.4 of the paper: each
model's own edge featurizer is applied to the SCHull edges on the projected
(unit-sphere) coordinates, and those edges are added to the radius-graph edges.

## Environment

The paper used Python 3.9, PyTorch 2.5.1 (CUDA 12.4) and the packages in
[`requirements.txt`](requirements.txt). Install SCHull itself from the
repository root with `pip install -e .`.

## Data

```bash
wget https://github.com/Utah-Math-Data-Science/SCHull4Science/releases/download/v1.0.0/Data.zip
unzip Data.zip
```

Reaction and Fold come from [DIG](https://github.com/divelab/DIG), LBA from
[atom3d](https://github.com/drorlab/atom3d). All are stored as LMDB (under 2 GB).
The first run preprocesses each split and builds the SCHull graphs (a few minutes).

## Run

From this directory (`experiments/proteins`):

```bash
python main_react.py --data_path <Data/Reaction-EC> --save_dir <out> --exp_name <name> --schull True
python main_fold.py  --data_path <Data/FoldData>    --save_dir <out> --exp_name <name> --schull True
python main_lba.py   --data_path <Data/LBA-split-by-sequence-identity-30> --save_dir <out> --exp_name <name> --schull True
```

`--schull False` trains the baseline without SCHull edges.

## License

MIT, copyright (c) 2025 Utah Math Data Science (see [`LICENSE`](LICENSE)).
This code includes components from [DIG](https://github.com/divelab/DIG).
