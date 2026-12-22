# PertTRACE: Code Repository

**Introducation video of our work**: [Overview of PertTRACE](xxx)

Welcome to the official code repository of **PertTRACE**.

This repository provides complete, reproducible code for data preprocessing, evidence space construction, and model training.

It might seem a little complicated, but don’t worry! We’ve put detailed, step-by-step instructions to help you get started quickly.

## Directory Structure

Here’s what the repository will look like once you’ve downloaded the evidence spaces and prepared the datasets.

```text
PertTRACE-main/
    ├── data.py                        # Download, preprocess and split datasets
    ├── model.py                       # Context-specific calibration and Evidence-guided Graph Transformer
    ├── train.py                       # Train, evaluate and export selected mediators
    ├── config.yaml                    # Data paths and training hyperparameters
    ├── environment.yml                # Conda environment
    ├── requirements.txt               # Core Python dependencies
    ├── biological priors/             # Source data for building evidence spaces
    │   ├── node/                      # Gene and pathway annotations
    │   └── edge/                      # Biological relationships and supporting literature
    ├── data/                          # Raw and processed perturbation datasets
    │   ├── Adamson K562/
    │   │   ├── raw/                   # Original GEARS release
    │   │   └── processed/             # Expression matrices, controls and condition splits
    │   ├── Norman K562/
    │   ├── Replogle K562/
    │   ├── Replogle RPE1/
    │   ├── Nadig Jurkat/
    │   └── Nadig HepG2/
    ├── evidence space/                # Evidence construction scripts and results
    │   ├── build_claims.py            # Extract individual claims from source records
    │   ├── build_graph.py             # Build the prior graph
    │   ├── identities.py              # Match identifiers across biological resources
    │   ├── build_evidence.py          # Compile node features and score edges by cell context
    │   ├── prompt.py                  # Prepare prompts for evidence retrieval and review
    │   ├── node evidence/
    │   │   ├── claims/                # Atomic Claim Ledger
    │   │   ├── node cards/            # Gene and pathway summaries in Markdown
    │   │   └── Compiled Tensor/       # Sparse node features and links to supporting claims
    │   └── edge evidence/
    │       ├── studies/               # Source assertions, reviewed findings and publications
    │       ├── edge cards/            # Full card archive and selected Markdown summaries
    │       └── edge evidence score/   # Edge scores and supporting study counts by dataset
    └── prior graph/                   # Prebuilt graph of genes, TFs and pathways
        ├── alignment/                 # Map dataset genes to graph nodes
        ├── nodes.tsv                  # Node identifiers and names
        ├── edges.tsv.gz               # Relationships between nodes
        ├── edge_index.npz             # Graph connections used by the model
        └── relation_index.json        # Names of relationship types
```

## Requirements

The manuscript environment uses **Python 3.10.15**, **PyTorch 2.5.1** and **PyTorch Geometric 2.6.1**. From the repository root, enter `PertTRACE-main/` and set up the [Conda environment](PertTRACE-main/environment.yml). Run all subsequent commands from this folder.

```bash
cd PertTRACE-main
conda env create -f environment.yml
conda activate perttrace
```

The current implementation uses PyTorch's native sparse operations. If you already have a Python environment, `python -m pip install -r requirements.txt` installs the core dependencies without PyG.

## Pipeline Overview

### Step 1. Download and preprocess the datasets

Let’s use **Adamson K562** as an example. You can download and preprocess any of the six datasets below using `data.py`. To switch datasets, replace `adamson` with the corresponding CLI key.

| CLI key | Source | Preprocessing | Non-control conditions |
|---|---|---|---:|
| `adamson` | [Adamson K562](https://dataverse.harvard.edu/api/access/datafile/6154417) | As in GRARS, keep the supplied log-normalized values for 5,060 features | 86 |
| `norman` | [Norman K562](https://dataverse.harvard.edu/api/access/datafile/6154020) | As in GRARS, keep 5,045 features and treat A+B and B+A as one pair | 105 singles, 131 pairs |
| `replogle_k562` | [Replogle K562](https://ndownloader.figshare.com/files/35773219) | Select TxPert cells, normalize counts and apply log1p | 1,087 |
| `rpe1` | [Replogle RPE1](https://ndownloader.figshare.com/files/35775606) | Select TxPert cells, normalize counts and apply log1p | 1,534 |
| `jurkat` | [Nadig Jurkat](https://huggingface.co/datasets/arcinstitute/State-Replogle-Filtered/tree/d790193bb2c93726541a75ca3fa873a92ed44da5) | As in STATE, keep the filtered cells and 6,546-gene panel | 1,537 |
| `hepg2` | [Nadig HepG2](https://huggingface.co/datasets/arcinstitute/State-Replogle-Filtered/tree/d790193bb2c93726541a75ca3fa873a92ed44da5) | As in STATE, keep the filtered cells and 6,546-gene panel | 1,340 |

Norman uses single-gene perturbations by default. The Replogle counts follow the [TxPert benchmark](https://zenodo.org/records/15420279). Jurkat and HepG2 use the filtered STATE release described in the paper's few-shot experiments.

```bash
# Download Adamson K562 only
python data.py download --dataset adamson
```

Before running `prepare` for the first time, download and extract the evidence spaces as described in Step 2.

```bash
# Download Adamson K562 if needed and preprocess it
python data.py prepare --dataset adamson --resume

# Download and prepare multiple datasets
python data.py prepare --datasets replogle_k562 rpe1 jurkat hepg2 --resume
```

Each dataset has its own `data/<dataset>/processed/` folder. Downloads go to `raw/` within the same dataset folder, except for the shared 30 GB STATE file in `data/_shared/STATE/raw/`.

### Step 2. Construct the evidence spaces

We build the **node and edge evidence spaces** from the original biological priors stored in `biological priors/`. To get these priors, download the archive from `xxx` and extract it into `PertTRACE-main/biological priors/`. You should see two folders there, `node/` and `edge/`.

If you’d like to use the **prebuilt evidence spaces**, download the archive from `xxx` and extract it into `PertTRACE-main/evidence space/`. You should see two folders there, `node evidence/` and `edge evidence/`.

You can also extend the evidence spaces with your own biological priors. First, use `identities.py` to match gene and pathway identifiers across sources.

- **Node evidence** — Break new annotations into individual claims, record each claim and its source in the Atomic Claim Ledger, and compile accepted claims into the Compiled Tensor.
- **Edge evidence** — Add new relationships to the prior graph, review studies that support or contradict each relationship, and calculate an evidence score for each cellular context.

Run `python "evidence space/build_evidence.py" --help` for the compilation commands.

### Step 3. Train PertTRACE

The default [config.yaml](PertTRACE-main/config.yaml) is ready for Adamson K562. Choose one command below.

```bash
python train.py --smoke-test     # Quick check on a small Adamson subset
python train.py                  # Full Adamson training
python train.py --data-dir "data/Norman K562/processed" --output-dir runs/norman
```

Training first calibrates the graph on control cells, then trains the **Evidence-guided Graph Transformer** to predict perturbation responses. Add `--resume` to continue a previous run.

### Step 4. Check outputs and interpret predictions

Open `runs/adamson/` for the default run or `runs/smoke/` for the quick check.

- **Checkpoints** — `checkpoints/` stores the calibrated graph, best predictor and training state.
- **Evaluation** — `logs/test_metrics.json` reports RMSE, DAC, PCC, DES and PDS by condition and their averages. `test_predicted_y.npy` and `test_indices.npy` store predictions and the corresponding cell indices.
- **Explanations** — `explanations/` stores selected TF and pathway coefficients, cell-level and condition-level summaries, and evidence references. Use the prediction outputs and relevant Node and Edge Cards to formulate a testable mechanistic hypothesis.

**PertTRACE Atlas** covers K562, RPE1, Jurkat and HepG2. The public link is [Human-readable evidence-traceable atlas of perturbation mecha-
nism explanations](xxx).
