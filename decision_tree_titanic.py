from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "titanic_decision_tree.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions_report.csv"
MODEL_PATH = OUTPUT_DIR / "trained_decision_tree_model.json"
TREE_SVG_PATH = OUTPUT_DIR / "decision_tree_plot.svg"
METRICS_PATH = OUTPUT_DIR / "accuracy_precision_report.txt"
REPORT_PATH = OUTPUT_DIR / "task7_decision_tree_report.txt"

FEATURE_COLUMNS = ["pclass", "sex_encoded", "age", "sibsp", "parch", "fare", "embarked_encoded"]
TARGET_COLUMN = "survived"


def gini_impurity(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    return float(1 - np.sum(probabilities**2))


def majority_class(y: np.ndarray) -> int:
    values, counts = np.unique(y, return_counts=True)
    return int(values[np.argmax(counts)])


def best_split(x: np.ndarray, y: np.ndarray) -> tuple[int | None, float | None, float]:
    base_gini = gini_impurity(y)
    best_feature = None
    best_threshold = None
    best_gain = 0.0

    for feature_index in range(x.shape[1]):
        values = np.unique(x[:, feature_index])
        if len(values) <= 1:
            continue
        thresholds = (values[:-1] + values[1:]) / 2
        for threshold in thresholds:
            left_mask = x[:, feature_index] <= threshold
            right_mask = ~left_mask
            if left_mask.sum() < 2 or right_mask.sum() < 2:
                continue
            left_gini = gini_impurity(y[left_mask])
            right_gini = gini_impurity(y[right_mask])
            weighted_gini = (left_mask.sum() / len(y)) * left_gini + (right_mask.sum() / len(y)) * right_gini
            gain = base_gini - weighted_gini
            if gain > best_gain:
                best_gain = float(gain)
                best_feature = feature_index
                best_threshold = float(threshold)

    return best_feature, best_threshold, best_gain


def build_tree(x: np.ndarray, y: np.ndarray, depth: int, max_depth: int, min_samples_split: int) -> dict:
    node = {
        "samples": int(len(y)),
        "gini": round(gini_impurity(y), 4),
        "survived_count": int((y == 1).sum()),
        "not_survived_count": int((y == 0).sum()),
        "predicted_class": int(majority_class(y)),
    }

    if depth >= max_depth or len(y) < min_samples_split or gini_impurity(y) == 0:
        node["type"] = "leaf"
        return node

    feature_index, threshold, gain = best_split(x, y)
    if feature_index is None or threshold is None or gain <= 0:
        node["type"] = "leaf"
        return node

    left_mask = x[:, feature_index] <= threshold
    right_mask = ~left_mask

    node.update(
        {
            "type": "decision",
            "feature": FEATURE_COLUMNS[feature_index],
            "threshold": round(threshold, 4),
            "information_gain": round(gain, 4),
            "left_rule": f"{FEATURE_COLUMNS[feature_index]} <= {threshold:.4f}",
            "right_rule": f"{FEATURE_COLUMNS[feature_index]} > {threshold:.4f}",
            "left": build_tree(x[left_mask], y[left_mask], depth + 1, max_depth, min_samples_split),
            "right": build_tree(x[right_mask], y[right_mask], depth + 1, max_depth, min_samples_split),
        }
    )
    return node


def predict_one(row: np.ndarray, tree: dict) -> int:
    node = tree
    while node["type"] != "leaf":
        feature_index = FEATURE_COLUMNS.index(node["feature"])
        if row[feature_index] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return int(node["predicted_class"])


def predict(x: np.ndarray, tree: dict) -> np.ndarray:
    return np.array([predict_one(row, tree) for row in x], dtype=int)


def train_test_split_manual(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    test_count = int(round(len(shuffled) * test_size))
    return shuffled.iloc[test_count:].copy(), shuffled.iloc[:test_count].copy()


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def count_leaves(tree: dict) -> int:
    if tree["type"] == "leaf":
        return 1
    return count_leaves(tree["left"]) + count_leaves(tree["right"])


def tree_depth(tree: dict) -> int:
    if tree["type"] == "leaf":
        return 1
    return 1 + max(tree_depth(tree["left"]), tree_depth(tree["right"]))


def draw_tree_svg(tree: dict) -> None:
    width = 1200
    height = 720
    node_w = 190
    node_h = 86
    level_gap = 150
    leaf_counter = {"value": 0}
    positions = {}

    def assign_positions(node: dict, depth: int) -> float:
        node_id = id(node)
        if node["type"] == "leaf":
            x = 100 + leaf_counter["value"] * 220
            leaf_counter["value"] += 1
        else:
            left_x = assign_positions(node["left"], depth + 1)
            right_x = assign_positions(node["right"], depth + 1)
            x = (left_x + right_x) / 2
        y = 50 + depth * level_gap
        positions[node_id] = (x, y)
        return x

    assign_positions(tree, 0)

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="600" y="28" text-anchor="middle" font-family="Arial" font-size="24" font-weight="700">Titanic Decision Tree</text>',
    ]

    def node_label(node: dict) -> list[str]:
        if node["type"] == "decision":
            return [
                f"{node['feature']} <= {node['threshold']}",
                f"gini = {node['gini']}",
                f"samples = {node['samples']}",
                f"survived/not = {node['survived_count']}/{node['not_survived_count']}",
            ]
        return [
            "Leaf",
            f"predict = {'survived' if node['predicted_class'] == 1 else 'not survived'}",
            f"gini = {node['gini']}",
            f"samples = {node['samples']}",
        ]

    def render(node: dict) -> None:
        x, y = positions[id(node)]
        if node["type"] == "decision":
            for child, branch_label in [(node["left"], "True"), (node["right"], "False")]:
                cx, cy = positions[id(child)]
                elements.append(f'<line x1="{x}" y1="{y + node_h / 2}" x2="{cx}" y2="{cy - node_h / 2}" stroke="#555" stroke-width="2"/>')
                mx, my = (x + cx) / 2, (y + cy) / 2
                elements.append(f'<text x="{mx}" y="{my - 8}" text-anchor="middle" font-family="Arial" font-size="12">{branch_label}</text>')
                render(child)

        fill = "#e7f5ff" if node["type"] == "decision" else "#ebfbee"
        elements.append(f'<rect x="{x - node_w / 2}" y="{y - node_h / 2}" width="{node_w}" height="{node_h}" rx="8" fill="{fill}" stroke="#333"/>')
        for i, text in enumerate(node_label(node)):
            elements.append(f'<text x="{x}" y="{y - 24 + i * 18}" text-anchor="middle" font-family="Arial" font-size="12">{text}</text>')

    render(tree)
    elements.append("</svg>")
    TREE_SVG_PATH.write_text("\n".join(elements), encoding="utf-8")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    OUTPUT_DIR.mkdir(exist_ok=True)

    df["sex_encoded"] = df["sex"].map({"male": 0, "female": 1})
    df["embarked_encoded"] = df["embarked"].map({"C": 0, "Q": 1, "S": 2})
    df["family_size"] = df["sibsp"] + df["parch"] + 1

    missing_values = df.isnull().sum()
    class_distribution = df[TARGET_COLUMN].value_counts().sort_index()
    train_df, test_df = train_test_split_manual(df, test_size=0.2, random_state=42)

    x_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)

    max_depth = 3
    min_samples_split = 4
    tree = build_tree(x_train, y_train, depth=0, max_depth=max_depth, min_samples_split=min_samples_split)
    predictions = predict(x_test, tree)
    model_metrics = metrics(y_test, predictions)

    predictions_df = test_df[["passenger_id", "pclass", "sex", "age", "fare", "embarked", TARGET_COLUMN]].copy()
    predictions_df["actual_label"] = np.where(y_test == 1, "survived", "not_survived")
    predictions_df["predicted_label"] = np.where(predictions == 1, "survived", "not_survived")
    predictions_df["correct_prediction"] = y_test == predictions
    predictions_df = predictions_df.sort_values("passenger_id")
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    model_summary = {
        "algorithm": "manual Gini Decision Tree",
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "tree_depth": tree_depth(tree),
        "leaf_count": count_leaves(tree),
        "metrics": model_metrics,
        "tree": tree,
    }
    MODEL_PATH.write_text(json.dumps(model_summary, indent=2), encoding="utf-8")
    draw_tree_svg(tree)

    metrics_text = "\n".join(
        [
            "Accuracy And Precision Report",
            "=" * 58,
            f"Accuracy: {model_metrics['accuracy']:.4f}",
            f"Precision: {model_metrics['precision']:.4f}",
            f"Recall: {model_metrics['recall']:.4f}",
            f"F1 Score: {model_metrics['f1_score']:.4f}",
            "",
            "Confusion Matrix",
            f"True Positive: {model_metrics['true_positive']}",
            f"True Negative: {model_metrics['true_negative']}",
            f"False Positive: {model_metrics['false_positive']}",
            f"False Negative: {model_metrics['false_negative']}",
        ]
    )
    METRICS_PATH.write_text(metrics_text, encoding="utf-8")

    lines = []
    lines.append("Edutech Solution Data Science Internship - Task 7")
    lines.append("=" * 58)
    lines.append("")
    lines.append("Task: Decision Tree using Titanic Dataset")
    lines.append("")
    lines.append("1. Dataset Shape")
    lines.append(f"Rows: {df.shape[0]}")
    lines.append(f"Columns after encoding: {df.shape[1]}")
    lines.append("")
    lines.append("2. Features And Target")
    lines.append(f"Features: {', '.join(FEATURE_COLUMNS)}")
    lines.append(f"Target: {TARGET_COLUMN}")
    lines.append("")
    lines.append("3. Missing Values")
    lines.append(missing_values.to_string())
    lines.append("")
    lines.append("4. Class Distribution")
    lines.append(class_distribution.to_string())
    lines.append("")
    lines.append("5. Train-Test Split")
    lines.append(f"Training rows: {len(train_df)}")
    lines.append(f"Testing rows: {len(test_df)}")
    lines.append("Test size: 20%")
    lines.append("Random state: 42")
    lines.append("")
    lines.append("6. Model")
    lines.append("Model used: Manual Gini-based Decision Tree")
    lines.append(f"Max depth: {max_depth}")
    lines.append(f"Min samples split: {min_samples_split}")
    lines.append(f"Tree depth: {tree_depth(tree)}")
    lines.append(f"Leaf count: {count_leaves(tree)}")
    lines.append("")
    lines.append("7. Evaluation")
    lines.append(f"Accuracy: {model_metrics['accuracy']:.4f}")
    lines.append(f"Precision: {model_metrics['precision']:.4f}")
    lines.append(f"Recall: {model_metrics['recall']:.4f}")
    lines.append(f"F1 Score: {model_metrics['f1_score']:.4f}")
    lines.append("")
    lines.append("8. Interpretation")
    lines.append("- Decision tree splits data into smaller groups using feature thresholds.")
    lines.append("- Gini impurity is used to choose useful splits.")
    lines.append("- The tree structure is easy to interpret compared with many black-box models.")
    lines.append("- Max depth acts like pruning and helps reduce overfitting.")
    lines.append("")
    lines.append("9. Output Files")
    lines.append("outputs/trained_decision_tree_model.json")
    lines.append("outputs/decision_tree_plot.svg")
    lines.append("outputs/predictions_report.csv")
    lines.append("outputs/accuracy_precision_report.txt")
    lines.append("outputs/task7_decision_tree_report.txt")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Tree plot saved to: {TREE_SVG_PATH}")
    print(f"Predictions saved to: {PREDICTIONS_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Full report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
