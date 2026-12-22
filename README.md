# Decision Tree Classification: Iris

A beginner-friendly machine learning mini-project for interview preparation. It
trains Decision Tree classifiers on scikit-learn's built-in Iris dataset and
shows how model depth affects training and validation accuracy.

## What this project demonstrates

- Inspecting a classification dataset
- Making stratified 60%/20%/20% train, validation, and test splits
- Training trees with Gini impurity at depths `1`, `3`, and `None`
- Selecting a model using validation accuracy (with a shallower-tree tie-break)
- Reading text rules and tracing one sample's decision path
- Evaluating once on an untouched test set
- Plotting trees and a labeled confusion matrix

The script reports the observed results instead of assuming that every deeper
tree overfits. Whether overfitting occurs must be judged from training and
validation performance for the particular data and split.

## Setup and run

From this folder, create and activate a virtual environment if desired, then run:

```powershell
python -m pip install -r requirements.txt
python decision_tree.py
```

On macOS or Linux, the commands are the same after activating your preferred
Python virtual environment.

## Project structure

```text
Decision_Tree/
|-- decision_tree.py
|-- requirements.txt
|-- README.md
|-- .gitignore
`-- results/
    |-- decision_tree_depth_1.png
    |-- decision_tree_depth_3.png
    |-- decision_tree_depth_None.png
    `-- confusion_matrix.png
```

The `results/` images are regenerated whenever the script runs. Tree nodes show
the split condition, Gini impurity, sample count, class counts (`value`), and
predicted class. No feature scaling is needed because a Decision Tree learns
threshold-based rules and is not distance-based.

## Interview talking points

- **Why stratify?** It preserves class proportions in each data split.
- **Why validation data?** It lets us compare model choices without looking at
  the final test results.
- **Why leave the test set untouched?** It provides a less biased estimate of
  performance on unseen data after model selection.
- **What is Gini impurity?** It measures how mixed the classes are at a node. A
  value of zero means that all samples at that node belong to one class.
- **What is macro averaging?** Calculate a metric separately for each class and
  take the unweighted mean, so every class contributes equally.
- **What does `max_depth=None` mean?** The tree may keep splitting until other
  stopping rules apply; it does not guarantee that the fitted tree will be deep.
