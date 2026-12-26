
import os
import json
import numpy as np
import pandas as pd

# 1. FOLDER SETUP

INPUT_DIR = "../Output"
OUTPUT_DIR = "."
MODEL_DIR = os.path.join(OUTPUT_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)
print("Loading input files...")

# 2. LOAD INPUT FILES

with open(os.path.join(INPUT_DIR, "day11_handoff.json"), "r") as file:
    handoff = json.load(file)
data = pd.read_csv(
    os.path.join(INPUT_DIR, "past_features.csv")
)
split_data = pd.read_csv(
    os.path.join(INPUT_DIR, "split_ids.csv")
)
development_ids = pd.read_csv(
    os.path.join(INPUT_DIR, "development_ids.csv")
)
data["event_id"] = data["event_id"].astype(str)
split_data["record_id"] = split_data["record_id"].astype(str)
development_ids["event_id"] = development_ids["event_id"].astype(str)
data["event_time"] = pd.to_datetime(data["event_time"])

# 3. SELECT BASE FEATURES

BASE_FEATURES = handoff["feature_columns"]
for column in BASE_FEATURES:
    data[column] = pd.to_numeric(
        data[column], errors="coerce"
    )

# 4. BUILD HISTORICAL PAYMENT GRAPH

graph_edges = []
event_lookup = data.set_index("event_id").to_dict("index")
for _, row in data.iterrows():
    current_id = str(row["event_id"])
    current_account = str(row["account_id"])
    current_time = row["event_time"]
    previous_ids = row.get("prior_event_ids", "")
    if pd.isna(previous_ids):
        continue
    for previous_id in str(previous_ids).split(";"):
        previous_id = previous_id.strip()
        if not previous_id or previous_id not in event_lookup:
            continue
        previous_event = event_lookup[previous_id]
        if (
            current_account == str(previous_event["account_id"])
            and previous_event["event_time"] < current_time
        ):
            graph_edges.append({
                "event_id": current_id,
                "neighbor_event_id": previous_id,
                "account_id": current_account
            })
graph_edges = pd.DataFrame(graph_edges)
graph_edges.to_csv(
    os.path.join(OUTPUT_DIR, "graph_edges.csv"),
    index=False
)
print("Historical graph created.")

# 5. CREATE NEIGHBOUR FEATURES

feature_lookup = data.set_index("event_id")
graph_feature_rows = []
for _, row in data.iterrows():
    current_id = str(row["event_id"])
    neighbors = graph_edges[
        graph_edges["event_id"] == current_id
    ]["neighbor_event_id"].tolist()
    if neighbors:
        neighbor_means = feature_lookup.loc[
            neighbors, BASE_FEATURES
        ].mean()
    else:
        neighbor_means = pd.Series(
            np.nan,
            index=BASE_FEATURES
        )
    feature_row = {
        "event_id": current_id,
        "account_id": row["account_id"],
        "event_time": row["event_time"],
        "amount": row["amount"],
        "review_label": row["review_label"],
        "neighbor_count": len(neighbors)
    }
    for column in BASE_FEATURES:
        feature_row[column] = row[column]
        feature_row["neighbor_mean_" + column] = (
            neighbor_means[column]
        )
    graph_feature_rows.append(feature_row)
graph_features = pd.DataFrame(graph_feature_rows)
graph_features.to_csv(
    os.path.join(OUTPUT_DIR, "graph_features.csv"),
    index=False
)

# 6. PREPARE TRAINING AND DEVELOPMENT DATA

split_lookup = split_data[
    ["record_id", "split"]
].rename(
    columns={"record_id": "event_id"}
)
graph_features = graph_features.merge(
    split_lookup,
    on="event_id",
    how="left"
)
development_set = set(
    development_ids["event_id"]
)
training_data = graph_features[
    graph_features["split"].str.lower() == "train"
].copy()
development_data = graph_features[
    graph_features["event_id"].isin(development_set)
].copy()
if training_data.empty or development_data.empty:
    raise ValueError("Training or development data is empty.")
if set(development_data["event_id"]) != development_set:
    raise ValueError("Some development IDs are missing.")
if not (
    development_data["split"].str.lower() == "validation"
).all():
    raise ValueError("Development IDs must belong to validation split.")

print("Training records:", len(training_data))
print("Development records:", len(development_data))

# 7. PREPARE MODEL FEATURES

NEIGHBOR_FEATURES = [
    "neighbor_mean_" + column
    for column in BASE_FEATURES
]
MODEL_FEATURES = (
    BASE_FEATURES
    + NEIGHBOR_FEATURES
    + ["neighbor_count"]
)
for column in MODEL_FEATURES:
    training_data[column] = pd.to_numeric(
        training_data[column], errors="coerce"
    )
    development_data[column] = pd.to_numeric(
        development_data[column], errors="coerce"
    )
training_data[MODEL_FEATURES] = (
    training_data[MODEL_FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )
)
development_data[MODEL_FEATURES] = (
    development_data[MODEL_FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )
)
training_medians = (
    training_data[MODEL_FEATURES].median().fillna(0)
)
X_train = training_data[MODEL_FEATURES].fillna(
    training_medians
).to_numpy(dtype=float)
X_development = development_data[MODEL_FEATURES].fillna(
    training_medians
).to_numpy(dtype=float)
feature_means = X_train.mean(axis=0)
feature_stds = X_train.std(axis=0)
feature_stds[feature_stds == 0] = 1
X_train = (X_train - feature_means) / feature_stds
X_development = (
    X_development - feature_means
) / feature_stds

# 8. CONVERT LABELS

def convert_labels(labels):
    labels = labels.astype(str).str.strip().str.lower()
    converted = labels.map({
        "routine": 0,
        "review": 1
    })
    if converted.isna().any():
        raise ValueError("Unexpected review label found.")
    return converted.to_numpy(dtype=int)
y_train = convert_labels(
    training_data["review_label"]
)
if len(np.unique(y_train)) < 2:
    raise ValueError("Training data must contain both classes.")

# 9. INITIALIZE NEURAL NETWORK
def sigmoid(values):
    values = np.clip(values, -500, 500)
    return 1 / (1 + np.exp(-values))
np.random.seed(2026)
input_size = X_train.shape[1]
hidden_size = 8
output_size = 1
W1 = np.random.randn(
    input_size, hidden_size
) * np.sqrt(2 / input_size)
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(
    hidden_size, output_size
) * np.sqrt(1 / hidden_size)
b2 = np.zeros((1, output_size))

# 10. TRAIN NEURAL NETWORK

learning_rate = 0.01
epochs = 3000
class_counts = np.bincount(y_train, minlength=2)
sample_weights = np.array([
    len(y_train) / (2 * class_counts[label])
    for label in y_train
]).reshape(-1, 1)
sample_weights = sample_weights / sample_weights.mean()
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8
parameters = {
    "W1": W1,
    "b1": b1,
    "W2": W2,
    "b2": b2
}
first_moments = {
    key: np.zeros_like(value)
    for key, value in parameters.items()
}
second_moments = {
    key: np.zeros_like(value)
    for key, value in parameters.items()
}
for epoch in range(1, epochs + 1):

    # Forward propagation
    Z1 = X_train @ W1 + b1
    A1 = np.maximum(0, Z1)
    Z2 = A1 @ W2 + b2
    predictions = sigmoid(Z2)
    y_column = y_train.reshape(-1, 1)
    output_gradient = (
        (predictions - y_column) * sample_weights
    ) / len(y_train)

    # Backpropagation
    dW2 = A1.T @ output_gradient
    db2 = np.sum(
        output_gradient,
        axis=0,
        keepdims=True
    )
    hidden_gradient = output_gradient @ W2.T
    hidden_gradient[Z1 <= 0] = 0
    dW1 = X_train.T @ hidden_gradient
    db1 = np.sum(
        hidden_gradient,
        axis=0,
        keepdims=True
    )
    gradients = {
        "W1": dW1,
        "b1": db1,
        "W2": dW2,
        "b2": db2
    }

    # Adam optimizer
    for key in parameters:
        first_moments[key] = (
            beta1 * first_moments[key]
            + (1 - beta1) * gradients[key]
        )
        second_moments[key] = (
            beta2 * second_moments[key]
            + (1 - beta2) * gradients[key] ** 2
        )
        corrected_first = (
            first_moments[key] / (1 - beta1 ** epoch)
        )
        corrected_second = (
            second_moments[key] / (1 - beta2 ** epoch)
        )
        parameters[key] -= (
            learning_rate * corrected_first
            / (np.sqrt(corrected_second) + epsilon)
        )
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]
    if epoch % 500 == 0:
        print("Completed epoch:", epoch)
print("Neural network training completed.")

# 11. GENERATE DEVELOPMENT PREDICTIONS

Z1_dev = X_development @ W1 + b1
A1_dev = np.maximum(0, Z1_dev)
Z2_dev = A1_dev @ W2 + b2
development_scores = sigmoid(Z2_dev).flatten()
decision_threshold = 0.5
development_predictions = (
    development_scores >= decision_threshold
).astype(int)
prediction_output = development_data[
    [
        "event_id",
        "account_id",
        "event_time",
        "amount",
        "review_label"
    ]
].copy()
prediction_output["neural_score"] = development_scores
prediction_output["neural_prediction"] = (
    development_predictions
)
prediction_output["prediction_label"] = np.where(
    development_predictions == 1,
    "review",
    "routine"
)
prediction_output = prediction_output.sort_values(
    by=["neural_score", "event_id"],
    ascending=[False, True]
).reset_index(drop=True)
prediction_output["neural_rank"] = range(
    1, len(prediction_output) + 1
)
prediction_output["in_neural_top10"] = (
    prediction_output["neural_rank"] <= 10
)
prediction_output.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "development_predictions.csv"
    ),
    index=False
)

# 12. SAVE TRAINED NEURAL MODEL

np.savez_compressed(
    os.path.join(
        MODEL_DIR,
        "neural_priority_model.npz"
    ),
    W1=W1,
    b1=b1,
    W2=W2,
    b2=b2,
    model_features=np.array(MODEL_FEATURES),
    base_features=np.array(BASE_FEATURES),
    training_medians=training_medians.to_numpy(),
    feature_means=feature_means,
    feature_stds=feature_stds,
    hidden_size=hidden_size,
    learning_rate=learning_rate,
    epochs=epochs,
    random_seed=2026,
    decision_threshold=decision_threshold
)

# 13. SAVE MODEL CONFIGURATION

model_config = {
    "model_name": "Graph-Based Neural Priority Model",
    "model_type": "One Hidden Layer Neural Network",
    "input_features": MODEL_FEATURES,
    "base_features": BASE_FEATURES,
    "neighbour_features": NEIGHBOR_FEATURES,
    "hidden_size": hidden_size,
    "output_size": output_size,
    "hidden_activation": "ReLU",
    "output_activation": "Sigmoid",
    "optimizer": "Adam",
    "learning_rate": learning_rate,
    "epochs": epochs,
    "random_seed": 2026,
    "decision_threshold": decision_threshold,
    "training_records": len(training_data),
    "development_records": len(development_data)
}
with open(
    os.path.join(MODEL_DIR, "neural_model_config.json"),
    "w"
) as file:
    json.dump(model_config, file, indent=4)

# 14. FINAL SUMMARY
print("\\nDAY 11 NEURAL MODEL COMPLETED")
print("Training records:", len(training_data))
print("Development records:", len(development_data))
print("Graph connections:", len(graph_edges))
print("\\nGenerated files:")
print("graph_edges.csv")
print("graph_features.csv")
print("development_predictions.csv")
print("model/neural_priority_model.npz")
print("model/neural_model_config.json")
print("\\nAll generated files are saved in todays output.")
