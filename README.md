# RESTage   

***2026/12/03 UPDATING***

## An enhanced multi-task language model identifies regulators of immune resilience during aging

All core steps and optional analyses are part of this repository. The single
[project-wide requirements inventory](REQUIREMENTS.md) centralizes runtime and
package dependencies; each module README focuses on its commands and data
contracts.

Aging leads to the accumulation of senescence-associated secretory phenotypes (SASPs), which exert chronic immunosuppressive effects and impair T cell activation, survival, and effector function. This progressive dysfunction undermines immune surveillance and reduces the efficacy of immunotherapies in older individuals. Here, we present RESTage, an immune resilience evaluation framework employing a multi-task transformer trained on single-cell transcriptomic profiles from diverse immune tissues, which identifies resilience markers with the potential to resist aging-associated SASP-mediated suppression (https://relab.xidian.edu.cn/RESTage/).

RESTage employs multi-task learning and attention mechanisms to model high-order interactions between SASP genes and immune transcriptional states, enabling the identification of key markers that confer functional resistance to immunosuppression.

## Workflow and modules

The repository is organized into four distinct stages. See the
[workflow map, compact examples, data shapes, and orchestration guidance](docs/workflow_examples.md)
for the cross-stage data flow and example commands.

<p align="center">
  <img width="2100" alt="RESTage workflow overview" src="https://github.com/user-attachments/assets/ea491c01-5558-45d6-9b74-77da4c4ada0f" />
</p>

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

