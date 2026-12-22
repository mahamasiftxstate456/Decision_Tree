"""Beginner-friendly Decision Tree classification with the Iris dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


# Save output beside this script, even when the script is run from another folder.
PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"


def print_dataset_information(iris, features, targets):
    """Print a small overview so we understand the data before modeling."""
    print("\n=== Iris dataset ===")
    print(f"Dataset shape: {features.shape}")
    print(f"Feature names: {list(iris.feature_names)}")
    print(f"Class names: {[str(name) for name in iris.target_names]}")

    class_counts = np.bincount(targets)
    class_distribution = {
        str(class_name): int(class_counts[class_index])
        for class_index, class_name in enumerate(iris.target_names)
    }
    print(f"Class distribution: {class_distribution}")
    print("First five samples:")
    print(features[:5])


def save_tree_visualization(model, depth_label, feature_names, class_names):
    """Plot one trained tree and save it as a PNG file."""
    plt.figure(figsize=(18, 10))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        impurity=True,       # Display Gini impurity.
        proportion=False,   # Display sample counts and class counts.
        precision=2,        # Display readable splitting thresholds.
    )
    plt.title(f"Iris Decision Tree (max_depth={depth_label})")
    plt.tight_layout()
    output_path = RESULTS_DIR / f"decision_tree_depth_{depth_label}.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Tree visualization saved to: {output_path}")


def explain_decision_path(model, sample, feature_names, class_names):
    """Explain every split followed by one sample through the selected tree."""
    tree = model.tree_
    visited_nodes = model.decision_path(sample.reshape(1, -1)).indices

    print("\n=== Decision path for the first test sample ===")
    readable_values = {
        feature_name: float(value)
        for feature_name, value in zip(feature_names, sample)
    }
    print(f"Feature values: {readable_values}")

    for node_id in visited_nodes:
        # A leaf has no useful feature split, so report the final prediction.
        if tree.children_left[node_id] == tree.children_right[node_id]:
            predicted_index = int(np.argmax(tree.value[node_id][0]))
            print(
                f"Node {node_id} is a leaf -> predicted class: "
                f"{class_names[predicted_index]}"
            )
            continue

        feature_index = tree.feature[node_id]
        threshold = tree.threshold[node_id]
        feature_value = sample[feature_index]
        condition_is_true = feature_value <= threshold
        direction = "left" if condition_is_true else "right"
        comparison = "<=" if condition_is_true else ">"
        print(
            f"Node {node_id}: {feature_names[feature_index]} "
            f"({feature_value:.2f}) {comparison} {threshold:.2f} -> go {direction}"
        )


def save_confusion_matrix(model, test_features, test_targets, class_names):
    """Create a labeled confusion matrix and save it as a PNG file."""
    ConfusionMatrixDisplay.from_estimator(
        model,
        test_features,
        test_targets,
        display_labels=class_names,
        cmap="Blues",
        colorbar=False,
    )
    plt.title("Confusion Matrix - Selected Decision Tree")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.tight_layout()
    output_path = RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved to: {output_path}")


def main():
    """Load data, train candidate trees, select one, and evaluate it."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    iris = load_iris()

    # X contains the input features used to make a prediction.
    X = iris.data
    # y contains the correct class label that the model learns to predict.
    y = iris.target

    print_dataset_information(iris, X, y)

    # First keep 60% for training and reserve 40% for validation plus testing.
    # Stratification keeps the three classes equally represented in every split.
    X_train, X_remaining, y_train, y_remaining = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=42,
        stratify=y,
    )
    # Divide the remaining 40% equally: 20% validation and 20% testing.
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_remaining,
        y_remaining,
        test_size=0.50,
        random_state=42,
        stratify=y_remaining,
    )

    print("\n=== Data split ===")
    print(f"Training samples: {len(X_train)} (60%)")
    print(f"Validation samples: {len(X_validation)} (20%)")
    print(f"Test samples: {len(X_test)} (20%)")

    depth_options = [1, 3, None]
    trained_models = []

    print("\n=== Training and validation comparison ===")
    for max_depth in depth_options:
        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=max_depth,
            random_state=42,
        )
        model.fit(X_train, y_train)

        training_accuracy = model.score(X_train, y_train)
        validation_accuracy = model.score(X_validation, y_validation)
        trained_models.append((max_depth, model, validation_accuracy))

        depth_label = "None" if max_depth is None else str(max_depth)
        print(
            f"max_depth={depth_label:<4} | "
            f"training accuracy={training_accuracy:.4f} | "
            f"validation accuracy={validation_accuracy:.4f}"
        )

        print(f"\nRules for max_depth={depth_label}:")
        print(export_text(model, feature_names=list(iris.feature_names)))
        save_tree_visualization(
            model,
            depth_label,
            list(iris.feature_names),
            list(iris.target_names),
        )

    # Select only with validation results, leaving the test set untouched.
    # On a tie, prefer the shallower model because it is easier to explain.
    best_depth, best_model, best_validation_accuracy = max(
        trained_models,
        key=lambda result: (
            result[2],
            -(result[1].get_depth()),
        ),
    )
    best_depth_label = "None" if best_depth is None else str(best_depth)
    print("\n=== Model selection ===")
    print(
        f"Selected max_depth={best_depth_label} with validation accuracy "
        f"{best_validation_accuracy:.4f}."
    )
    print(
        "This choice reflects these validation results; deeper trees do not "
        "automatically overfit in every dataset or split."
    )

    explain_decision_path(
        best_model,
        X_test[0],
        list(iris.feature_names),
        list(iris.target_names),
    )

    # Evaluate once on the untouched test set for an unbiased final estimate.
    test_predictions = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_predictions)

    # Macro averaging calculates a metric for each class separately, then takes
    # their unweighted mean. Each class matters equally, regardless of its size.
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0,
    )

    print("\n=== Untouched test set evaluation ===")
    print(f"Accuracy:        {test_accuracy:.4f}")
    print(f"Macro precision: {macro_precision:.4f}")
    print(f"Macro recall:    {macro_recall:.4f}")
    print(f"Macro F1-score:  {macro_f1:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            test_predictions,
            target_names=iris.target_names,
            zero_division=0,
        )
    )

    save_confusion_matrix(
        best_model,
        X_test,
        y_test,
        list(iris.target_names),
    )


if __name__ == "__main__":
    main()
