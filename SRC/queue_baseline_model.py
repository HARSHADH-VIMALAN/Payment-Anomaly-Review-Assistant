
import numpy as np
class QueueBaselineModel:
    def __init__(self, model_path="todays output/model/queue_baseline_model.npz"):
        self.model = np.load(model_path, allow_pickle=False)
        self.weights = self.model["weights"]
        self.feature_columns = self.model["feature_columns"].astype(str).tolist()
        self.feature_means = self.model["feature_means"]
        self.feature_stds = self.model["feature_stds"]
        self.training_medians = self.model["training_medians"]
        self.decision_threshold = float(self.model["decision_threshold"])
    def sigmoid(self, values):
        values = np.clip(values, -500, 500)
        return 1 / (1 + np.exp(-values))
    def predict(self, data):
        data = data[self.feature_columns].copy()
        for column in self.feature_columns:
            data[column] = np.asarray(
                data[column], dtype=float
            )
        data = data.replace([np.inf, -np.inf], np.nan)
        data = data.fillna(
            dict(zip(self.feature_columns, self.training_medians))
        )
        data = (
            data - self.feature_means
        ) / self.feature_stds
        X = data.to_numpy(dtype=float)
        X = np.column_stack([
            np.ones(len(X)),
            X
        ])
        scores = np.matmul(X, self.weights)
        probabilities = self.sigmoid(scores)
        predictions = (
            probabilities >= self.decision_threshold
        ).astype(int)
        return probabilities, predictions
if __name__ == "__main__":
    model = QueueBaselineModel()
    print("Queue Baseline Model loaded successfully.")
    print("Features:", model.feature_columns)
