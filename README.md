# RESTage   

***2026/12/03 UPDATING***

## An enhanced multi-task language model identifies regulators of immune resilience during aging
<<<<<<< HEAD
=======

All core steps and optional analyses are part of this repository. The single
[project-wide requirements inventory](REQUIREMENTS.md) centralizes runtime and
package dependencies; each module README focuses on its commands and data
contracts.
>>>>>>> 23ce83d814a65370f7870f3ccfe1fc4a280586aa

Aging leads to the accumulation of senescence-associated secretory phenotypes (SASPs), which exert chronic immunosuppressive effects and impair T cell activation, survival, and effector function. This progressive dysfunction undermines immune surveillance and reduces the efficacy of immunotherapies in older individuals. Here, we present RESTage, an immune resilience evaluation framework employing a multi-task transformer trained on single-cell transcriptomic profiles from diverse immune tissues, which identifies resilience markers with the potential to resist aging-associated SASP-mediated suppression (https://relab.xidian.edu.cn/RESTage/).

RESTage employs multi-task learning and attention mechanisms to model high-order interactions between SASP genes and immune transcriptional states, enabling the identification of key markers that confer functional resistance to immunosuppression.

<p align="center">
  <img width="70%" alt="RESTage workflow overview" src="https://github.com/user-attachments/assets/ea491c01-5558-45d6-9b74-77da4c4ada0f" />
</p>

## Workflow and modules
<<<<<<< HEAD
All core steps and optional analyses are part of this repository. The single
[project-wide requirements inventory](REQUIREMENTS.md) centralizes runtime and
package dependencies; each module README focuses on its commands and data
contracts.

The repository is organized into four stages plus optional analyses. Cross-stage
data shapes and example commands are collected in
[docs/workflow_examples.md](docs/workflow_examples.md).

| STEP 1 · Preprocessing and signal scoring | QC/imputation, SASP labels, communication scores, activity matrices | [README](main_code/STEP1_preprocess/README.md) |
| STEP 2 · Training and attention | Tokenisation, multitask training, attention export | [README](main_code/STEP2_training/README.md) |
| STEP 3 · Attention filtering and SHAP | Candidate interaction filtering and validation | [README](main_code/STEP3_attention_filtering/README.md) |
| STEP 4 · Single-cell composition | T-cell fractions and immune-subgroup abundance | [README](main_code/STEP4_cell_fraction/README.md) |
| Optional analyses | SASP reference retrieval, GPTCelltype annotation, bulk ssGSEA/deconvolution | [SASP](analysis/sasp_reference/README.md) · [GPTCelltype](analysis/gptcelltype/README.md) · [Bulk](analysis/bulk_immune_profiling/README.md) · [Figures](analysis/figure/README.md) |
| Shared reference assets | Cytokine targets, ligand–receptor pairs, gene mapping, activation sets | [README](data_references/README.md) |

## Running the pipeline

`config.yaml` holds the cohort, paths and analysis parameters; `run_step1.py`,
`run_step2.py` and `run_step3.py` read it, export the values as `RESTAGE_*`
environment variables, and call that stage's scripts in order with the
configured interpreters. Command-line flags override individual keys.

```bash
# Inspect the resolved commands first, then run a stage.
python run_step1.py --dry-run
python run_step1.py --organ liver --data-root /data/liver
python run_step2.py --organ liver --data-root /data/liver --seed 42
python run_step3.py --organ liver --cell T
```

Each stage keeps its own runtime (R for STEP 1/2 preparation, Python for
tokenisation, training, attention and SHAP), so a stage can be rerun alone.
Environment files live in `envs/`: `python-environment.yaml`,
`r-environment.yaml`, `requirements-step1.txt`, `requirements-step2.txt`, and
`install_r_packages.R`.

## Reproducibility

`--seed` defaults to `42` and is applied to `random`, `numpy`, `torch`
(CPU and all CUDA devices), `transformers.set_seed`, the `Trainer`, and the
stratified fold splits in STEP 2 and STEP 3. `--deterministic` is off by default;
enabling it turns on `torch.use_deterministic_algorithms` and disables cuDNN
autotuning for bit-exact reruns. `run_config.json` records every hyperparameter,
the seed, the determinism flag and the CLS initialisation formula for each run.

## Compute used for the study cohorts

Measured on a single NVIDIA RTX 3090 (24 GB), 20 CPU cores, 125 GB RAM, with
`--batch-size 20`, 2048 model positions, 15 epochs and 5-fold cross-validation.

Peak GPU memory per training process is about 20 GB at batch size 20 with 2048
positions, which sets the 24 GB card as the practical minimum. A STEP 3 SHAP run
on a 1500-cell cohort with a 2600-column design matrix peaks at 0.51 GiB of host
memory for the LR and RF explainers.

## License

Released under the terms in [LICENSE](LICENSE). Third-party provenance is
recorded in [NOTICE](NOTICE).
=======

The repository is organized into four distinct stages. See the
[workflow map, compact examples, data shapes, and orchestration guidance](docs/workflow_examples.md)
for the cross-stage data flow and example commands.

| Module | Role | Documentation |
|---|---|---|
| STEP 1 · Preprocessing and signal scoring | QC/imputation, SASP labels, communication scores, and activity matrices | [README](<main_code/STEP1.Preprocess&RidgeRegression/README.md>) |
| STEP 2 · Training and attention | Tokenization, multitask model training, and attention export | [README](main_code/STEP2.Training/README.md) |
| STEP 3 · Attention filtering and SHAP | Candidate interaction filtering and interaction validation | [README](main_code/STEP3.FilteringAttentionMap/README.md) |
| STEP 4 · Single-cell composition | T-cell fractions and immune-subgroup abundance | [README](main_code/STEP4.SingleCellTCellFractionAndImmuneSubgroupAbundance/README.md) |
| Optional analyses | SASP reference retrieval, bulk ssGSEA/TIMER/CIBERSORT, and GPTCelltype subgroup annotation | [SASP reference](analysis/sasp_reference/README.md) · [Bulk immune profiling](analysis/bulk_ssgsea_timer_cibersort/README.md) · [GPTCelltype](analysis/gptcelltype/README.md) |
| Shared reference assets | Cytokine targets, ligand–receptor pairs, gene mapping, and activation gene sets | [README](data_references/README.md) |

Stages and optional analyses have explicit input contracts and may use
different runtimes, so run them with the commands in their module READMEs.
GPTCelltype is an optional analysis in this repository that can produce
subgroup labels for STEP 4; it is invoked when needed.
>>>>>>> 23ce83d814a65370f7870f3ccfe1fc4a280586aa

