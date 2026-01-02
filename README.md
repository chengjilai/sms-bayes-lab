# SMS Spam Classification with Naive Bayes

This project implements a **Multinomial Naive Bayes** classifier for SMS spam detection, featuring a complete data science pipeline from raw data processing to statistical evaluation and automated report generation.

Key features include:
- **Probabilistic Modeling**: Derivation and implementation of Naive Bayes from first principles (Bayes' rule, conditional independence).
- **Statistical Inference**: Uncertainty quantification using **bootstrap confidence intervals** for metrics like Accuracy and F1-score.
- **Decision Analysis**: Evaluation of trade-offs using Precision-Recall curves and threshold sweeping.
- **Reproducibility**: A fully automated pipeline that downloads data, trains models, runs experiments, and generates a report with dynamic tables and figures.

## Repository Structure

The project is organized as follows:

- **`src/`**: Source code for the Python pipeline.
    - `main.py`: Entry point for the experiment pipeline.
    - `sms_bayes_lab/`: Core package containing modules for dataset handling, modeling, metrics, and plotting.
- **`writing/`**: Documentation and reporting.
    - `sms-bayes-lab.typ`: The main report source file in Typst.
    - `Makefile`: Build script for the PDF report.
    - `tables/` & `figures/`: Auto-generated assets (JSON, CSV, SVG) produced by the pipeline.
- **`data/`**: Local cache for the dataset (downloaded automatically).

## Quickstart

### 1. Run the Experiment Pipeline
The step handles data downloading, training, evaluation, and asset generation.

```bash
python src/main.py --bootstrap 2000 --out-dir writing/tables --fig-dir writing/figures
```

### 2. Build the Report

```bash
make -C writing
```

## Generated Outputs

The pipeline generates several artifacts used in the report:

- **Core Metrics**: `metrics.json`, `confusion_matrix.*`
- **Model Comparison**: `model_comparison.*` (Count vs. Binary features), `permutation_test.json`
- **Sensitivity Analysis**: `alpha_sweep.*` (Smoothing parameter), `vocab_sweep.*` (Vocabulary size)
- **Visualizations**: Precision-Recall curves, F1 threshold plots, and token length histograms.
