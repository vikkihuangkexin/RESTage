import os
import pickle
from pathlib import Path

import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression


def add_interaction_features(features, interactions):
    features = features.copy()
    for interaction in interactions:
        cytokine, gene = interaction.split("~", maxsplit=1)
        cytokine_column = f"cytosig_{cytokine}"
        gene_column = f"gene_{gene}"
        if cytokine_column not in features.columns or gene_column not in features.columns:
            raise ValueError(f"Missing predictor columns for interaction {interaction!r}.")
        features[f"Interaction_{cytokine}_{gene}"] = (
            features[cytokine_column] * features[gene_column]
        )
    return features


repo_root = Path(__file__).resolve().parents[2]
organ = os.environ.get("RESTAGE_ORGAN", "")
if not organ:
    raise SystemExit("Set RESTAGE_ORGAN to the input organ/cohort name before running this script.")

data_root = Path(os.environ.get("RESTAGE_DATA_ROOT", repo_root / "data_demo")).expanduser()
if not data_root.is_absolute():
    data_root = repo_root / data_root
data_root = data_root.resolve()
output_root = Path(os.environ.get("RESTAGE_OUTPUT_ROOT", data_root)).expanduser()
if not output_root.is_absolute():
    output_root = repo_root / output_root
output_root = output_root.resolve()

cell_type = os.environ.get("RESTAGE_CELL", "T").strip() or "T"
# Single seed for the train/test split and every stochastic estimator; the
# default matches the other stages so a config-free run is reproducible.
seed = int(os.environ.get("RESTAGE_SEED", "42"))
shap_dir = output_root / "senescence" / organ / "shap"
input_dir = shap_dir / "input" / cell_type
interaction_path = shap_dir / "by_map" / f"att_map_{cell_type}-Cell_Top20InMap.csv"
result_root = shap_dir / "result"
input_files = sorted(input_dir.glob("*_input.csv"))
if not input_files:
    raise FileNotFoundError(
        f"No SHAP input files found in: {input_dir}. Run STEP 3 `02` with "
        f"RESTAGE_CELL={cell_type} first."
    )
if not interaction_path.is_file():
    raise FileNotFoundError(
        f"Interaction edge table not found: {interaction_path}. Run STEP 3 "
        f"`01` with RESTAGE_CELL={cell_type} first."
    )

designs = []
activation = None
for input_file in input_files:
    design = pd.read_csv(input_file, index_col=0)
    if "activate" not in design.columns:
        raise ValueError(f"Missing 'activate' response column in {input_file}")
    response = design["activate"]
    if activation is None:
        activation = response
    elif not activation.equals(response):
        raise ValueError("Activation response values differ between the SHAP input files.")
    designs.append(design.drop(columns="activate"))

features = pd.concat(designs, axis=1)
features = features.loc[:, ~features.columns.duplicated()]
features.sort_index(axis=1, inplace=True)
features, activation = features.align(activation, join="inner", axis=0)
interaction_table = pd.read_csv(interaction_path)
interactions = (
    interaction_table["cy"].astype(str) + "~" + interaction_table["gene"].astype(str)
).tolist()
feature_count = features.shape[1]
features = add_interaction_features(features, interactions)

x_train, _, y_train, _ = train_test_split(
    features, activation, test_size=0.33, random_state=seed
)
models = {
    "MLP": MLPRegressor(
        hidden_layer_sizes=(100, 100), solver="lbfgs", alpha=1e-2, random_state=seed
    ),
    "SVR": GridSearchCV(SVR(kernel="linear"), {"C": [1]}, n_jobs=-1),
    "RF": RandomForestRegressor(random_state=seed),
    "LR": LinearRegression(n_jobs=-1),
}

for model_name, regressor in models.items():
    regressor.fit(x_train, y_train)
    explainer = shap.Explainer(regressor, x_train)
    shap_values = explainer(features)
    interaction_values = shap_values.values[:, feature_count:]

    result_dir = result_root / model_name / cell_type
    result_dir.mkdir(parents=True, exist_ok=True)
    interaction_frame = pd.DataFrame(
        interaction_values,
        index=features.index,
        columns=features.columns[feature_count:],
    )
    interaction_frame.to_csv(result_dir / "shap_interaction_FULL.csv", index_label="sample_id")

    # Keep the paired feature matrix with the same sample index and interaction
    # column order so downstream set generation can reproduce feature/SHAP links.
    interaction_inputs = features.iloc[:, feature_count:]
    interaction_inputs.to_csv(result_dir / "shap_input_merge.csv", index_label="sample_id")

    with (result_dir / "explainer.pkl").open("wb") as output_file:
        pickle.dump(explainer, output_file)
