# Immune-subgroup annotation

Optional R annotation step for immune clusters. It accepts marker tables or a
Seurat object and writes subgroup labels for downstream use in STEP 4.

| File | Input → output |
|---|---|
| `annotate_immune_subgroups.R` | Markers or Seurat RDS + explicit lineage vocabularies → `cluster_labels.tsv`, `block_map.tsv`, provenance |
| `apply_immune_subgroup_labels.R` | Label table + Seurat RDS → annotated Seurat RDS |
| `R/` | Required annotation, parsing, transport, and fallback helpers |

Marker tables use one row per `cluster, gene`; the example config shows the
additional fields. `cluster_labels.tsv` has one row per cluster, including
`label_final`, `lineage_block`, and `vocab_matched`. Manual labels and a
deterministic marker-rule fallback use the same output schema.

Run the example without credentials or network access:

```bash
bash examples/run_gptcelltype_demo.sh
```

For LLM annotation, copy `examples/annotation_example.json`, set the organ,
input, and allowed label vocabularies, then run:

```bash
Rscript annotate_immune_subgroups.R \
  --config my_config.json --model my-model-id
```

Set `OPENAI_API_KEY` in the environment. For hand labels, pass
`--fallback manual --manual-labels examples/manual_labels.tsv`.

To write labels onto a Seurat object, run
`apply_immune_subgroup_labels.R --labels <cluster_labels.tsv> --input <object.rds> --output <annotated.rds>`.
The module is optional and is invoked before STEP 4 when finer labels are
needed. See the project-wide [REQUIREMENTS.md](../../REQUIREMENTS.md) for
runtime dependencies.
