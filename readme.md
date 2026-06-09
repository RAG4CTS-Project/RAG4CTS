# RAG4CTS

Deployment version: [Apache IoTDB research branch](https://github.com/apache/iotdb/tree/research/rag4cts)

RAG4CTS is a retrieval-augmented time-series forecasting pipeline for short, aligned, equal-length multivariate samples.

This repository is a lightweight standalone implementation prepared for the generalizability experiments in the paper. It focuses on a clean, reproducible offline pipeline over public datasets, with unified dataset preparation, KB/Query construction, and standalone experiment scripts. The production-oriented deployment used in the real PRSOV monitoring workflow lives in the Apache IoTDB research branch linked above.

## Paper Overview

This repository accompanies the paper *Retrieval-Augmented Generation with Covariate Time Series* (KDD 2026). The paper studies high-stakes industrial forecasting scenarios where Time-Series Foundation Models are difficult to use directly because the available data is scarce, the useful patterns are short transient regimes, and the target dynamics are strongly coupled with covariates. In this setting, simply relying on the parametric memory of a pretrained TSFM is often not enough to produce physically consistent forecasts.

RAG4CTS addresses this problem with a training-free retrieval-augmented framework for covariate time series. Instead of storing learned embeddings only, it keeps a time-series-native knowledge base of raw historical regimes, retrieves relevant contexts with a two-stage weighted similarity mechanism, and uses proxy-guided context selection to improve inference without extra finetuning. The paper demonstrates that this design is effective for industrial predictive maintenance and was deployed in a real PRSOV monitoring workflow at China Southern Airlines.

## Method Overview

RAG4CTS follows a simple retrieval-augmented forecasting workflow for covariate time series. A raw industrial stream is first converted into short, aligned, fixed-length samples. The sample length is a dataset-level parameter rather than a global constant, so different datasets can use different total window sizes as long as the corresponding configuration is updated. These samples are stored in a time-series-native knowledge base rather than compressed into a single static embedding. At inference time, a query sample retrieves historically similar regimes by jointly considering the target behavior and the covariate dynamics, so the retrieved context is not only numerically similar but also physically meaningful.

The retrieved samples are then concatenated with the observed prefix of the query and passed to a TSFM backbone. In this standalone repository, the main verified backbone is `chronos-2`, while `tabpfn-ts` is exposed as an optional second backend. The current codebase is designed for generalizability experiments, so the main focus is a clean dataset interface, transparent KB/Query splitting, and a reproducible execution pipeline.

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Download Chronos-2 from [Hugging Face](https://huggingface.co/amazon/chronos-2).

3. Create a local checkpoint directory:

```bash
mkdir models
mkdir models/chronos-2
```

4. Put the downloaded Chronos-2 files under `models/chronos-2/`.

At minimum, this repository expects:

```text
models/
└── chronos-2/
    ├── config.json
    └── model.safetensors
```

5. Rebuild the processed datasets:

```bash
python scripts/prepare_datasets.py
```

6. Run the standalone generalizability experiments:

```bash
python scripts/execute.py --datasets all --backbones chronos-2 --gpu 0
```

7. For a quick smoke test:

```bash
python scripts/execute.py --datasets all --backbones chronos-2 --gpu -1 --max_queries 1 --max_k 2
```

## Repository Layout

```text
RAG4CTS/
├── datasets/
│   ├── metropt3/
│   │   ├── KB/
│   │   │   └── kb.csv
│   │   └── Query/
│   │       └── query.csv
│   ├── Hydraulic_system/
│   │   ├── KB/
│   │   │   └── kb.csv
│   │   └── Query/
│   │       └── query.csv
│   └── NASA_battery/
│       ├── KB/
│       │   └── kb.csv
│       └── Query/
│           └── query.csv
├── models/
│   └── chronos-2/
│       ├── config.json
│       └── model.safetensors
├── RAG4CTS/
├── scripts/
│   ├── execute.py
│   ├── prepare_datasets.py
│   └── run_rag.py
├── requirements.txt
└── README.md
```

## Installation

1. Create a Python environment.
2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Download Chronos-2 from [Hugging Face](https://huggingface.co/amazon/chronos-2).

4. Create `models/chronos-2/` under the project root and place the downloaded files there.

The expected local layout is:

```text
models/
└── chronos-2/
    ├── config.json
    └── model.safetensors
```

The Python package `chronos-forecasting` provides the `chronos` module, while `models/chronos-2/` stores the local model checkpoint loaded by the scripts.

## Rebuild Datasets

The original source data should stay under `datasets_unprocessed/`.

To rebuild the clean Git-friendly dataset layout:

```bash
python scripts/prepare_datasets.py
```

This script creates:

- `datasets/metropt3/KB/kb.csv` and `datasets/metropt3/Query/query.csv`
- `datasets/Hydraulic_system/KB/kb.csv` and `datasets/Hydraulic_system/Query/query.csv`
- `datasets/NASA_battery/KB/kb.csv` and `datasets/NASA_battery/Query/query.csv`

Each aggregated CSV stores all samples for that split and uses `sample_id` to identify each segment. The segment length is defined by the dataset configuration.

## General Sample Construction Rule

All datasets are converted into short forecasting samples with a unified logic:

1. Convert the raw scenario into non-overlapping samples.
2. Keep each sample at a fixed dataset-specific length defined in the configuration.
3. Preserve real timestamps when the dataset provides them.
4. If no timestamps exist, assign synthetic but unique timestamps so that samples remain temporally ordered.
5. Split samples by time so that older samples become `KB` and more recent samples become `Query`.

## Dataset-Specific Logic

### MetroPT3

- Uses the original timestamps from the raw CSV.
- Builds non-overlapping samples using the configured total window length.
- Keeps segments where `Motor_current > 5` at least once, so the compressor is under active operating load.
- Uses the documented healthy period and documented failure windows from the dataset report.
- Stores all `KB` samples in `KB/kb.csv` and all `Query` samples in `Query/query.csv`.

### Hydraulic System

- Uses stable cycles only.
- Each cycle is already a natural short sample.
- `PS1` is downsampled to the configured sample length for this dataset.
- Since the raw data has no timestamps, synthetic timestamps are assigned in cycle order.
- The first `85%` of valid cycles become `KB`, and the last `15%` become `Query`.

### NASA Battery

- Uses discharge cycles only.
- Each discharge cycle is resampled to the configured sample length for this dataset.
- The true cycle start time from metadata is used as the sample start timestamp.
- For each battery, cycles are sorted by time.
- The earlier `85%` of cycles become `KB`, and the later `15%` become `Query`.

## How To Process A New Time Series

If you want to bring a new dataset into the same RAG4CTS format, follow this rule:

1. Decide the forecasting window, such as `30 -> 30` or `48 -> 12`.
2. Convert the raw stream into non-overlapping short samples with a dataset-specific total length.
3. Pick one target variable and keep the relevant covariates.
4. Save all samples for each split into one CSV, and add a `sample_id` column so the scripts can split rows back into samples.
5. Sort samples by timestamp.
6. Split earlier samples into `KB/` and later samples into `Query/`.

The final aggregated split CSV should look like:

```csv
sample_id,time,target,covariate_1,covariate_2
sample_000001,2024-01-01 00:00:00, ...
sample_000001,2024-01-01 00:00:01, ...
sample_000002,2024-01-01 00:01:00, ...
...
```

## Run Experiments

Batch execution entry point:

```bash
python scripts/execute.py --datasets all --backbones chronos-2 --gpu 0
```

Single dataset entry point:

```bash
python scripts/run_rag.py --dataset Battery --backbone chronos-2 --gpu 0
python scripts/run_rag.py --dataset Metro --backbone chronos-2 --gpu 0
python scripts/run_rag.py --dataset UCI --backbone chronos-2 --gpu 0
```

Optional second backbone:

```bash
python scripts/run_rag.py --dataset Battery --backbone tabpfn-ts --gpu 0
```

Batch multiple datasets and backbones:

```bash
python scripts/execute.py --datasets Battery Metro UCI --backbones chronos-2 tabpfn-ts --gpu 0 --continue_on_error
```

If you want to force CPU mode, pass `--gpu -1`.

For a quick smoke test before running the full experiment, you can limit the run size:

```bash
python scripts/execute.py --datasets all --backbones chronos-2 --gpu -1 --max_queries 1 --max_k 2
```

## Notes

- `run_rag.py` reads dataset-specific metadata from the shared dataset configuration, including paths, target variable, covariates, feature list, sample length, and forecast window.
- `execute.py` is the only high-level launcher needed for running one or more datasets.
- The scripts save experiment outputs under `results/`.
- In the current public configuration, all three provided datasets use a total sample length of `60`, but this is a dataset parameter rather than a hardcoded global rule.
- The default result layout is:

```text
results/
├── chronos-2/
│   ├── battery/
│   ├── metro/
│   └── uci/
└── tabpfn-ts/
    ├── battery/
    ├── metro/
    └── uci/
```

- On some Windows environments, OpenMP library conflicts can appear when importing `torch`. The scripts already set `KMP_DUPLICATE_LIB_OK=TRUE` to improve compatibility in those cases.
- `tabpfn-ts` support is optional. The current repository is verified with `chronos-2`, while `tabpfn-ts` is implemented as an additional backend that requires its own packages to be installed first.
- The local paper PDF is intentionally not tracked by Git in this repository layout.
