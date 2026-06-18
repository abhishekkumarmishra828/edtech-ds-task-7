# Edutech Solution Data Science Internship - Task 7

## Task

Task 7 ka topic hai **Decision Tree**. PDF ke according Titanic Dataset par ye steps complete karne the:

- Decision tree model build karna
- Tree structure visualize karna
- Accuracy evaluate karna
- Precision evaluate karna
- Trained model submit karna

## Dataset

Dataset file:

```text
data/titanic_decision_tree.csv
```

Dataset Titanic survival classification ke liye use kiya gaya hai. Har row ek passenger ko represent karti hai.

Target column:

```text
survived
```

Target meaning:

- `0` = passenger did not survive
- `1` = passenger survived

## Columns

| Column | Type | Meaning |
|---|---|---|
| passenger_id | Integer | Unique passenger ID |
| pclass | Numerical | Passenger class |
| sex | Categorical | Passenger gender |
| age | Numerical | Passenger age |
| sibsp | Numerical | Siblings/spouses aboard |
| parch | Numerical | Parents/children aboard |
| fare | Numerical | Ticket fare |
| embarked | Categorical | Boarding port |
| survived | Binary | Survival target |

## Files

```text
README.md
decision_tree_titanic.py
requirements.txt
data/titanic_decision_tree.csv
outputs/trained_decision_tree_model.json
outputs/decision_tree_plot.svg
outputs/predictions_report.csv
outputs/accuracy_precision_report.txt
outputs/task7_decision_tree_report.txt
```

## How I Completed The Task

### 1. Loaded Dataset

```python
df = pd.read_csv("data/titanic_decision_tree.csv")
```

This loads the Titanic dataset into a Pandas DataFrame.

### 2. Encoded Categorical Columns

Decision tree needs numerical input, so categorical columns were encoded.

```text
sex: male = 0, female = 1
embarked: C = 0, Q = 1, S = 2
```

### 3. Selected Features And Target

Features:

```text
pclass
sex_encoded
age
sibsp
parch
fare
embarked_encoded
```

Target:

```text
survived
```

### 4. Checked Missing Values

```python
df.isnull().sum()
```

The dataset has no missing values.

### 5. Split Data Into Train And Test Sets

The dataset was split into:

- 80% training data
- 20% testing data

Training data is used to build the decision tree. Testing data is used to evaluate accuracy and precision.

### 6. Built Decision Tree Model

The script builds a Gini-based decision tree.

Important settings:

```text
max_depth = 3
min_samples_split = 4
```

`max_depth` keeps the tree small and helps reduce overfitting.

### 7. Evaluated Accuracy And Precision

Generated metrics:

```text
outputs/accuracy_precision_report.txt
```

Metrics include:

- accuracy
- precision
- recall
- F1-score
- confusion matrix values

### 8. Visualized Tree Structure

Tree visualization:

```text
outputs/decision_tree_plot.svg
```

This SVG shows decision nodes, leaf nodes, Gini impurity, sample counts, and predicted classes.

### 9. Saved Trained Model

Trained model summary:

```text
outputs/trained_decision_tree_model.json
```

This file stores:

- selected features
- max depth
- split rules
- Gini values
- leaf predictions
- evaluation metrics

## Key Analysis Summary

- This is a binary classification task.
- The target is passenger survival.
- Decision tree uses feature thresholds to split data.
- Gini impurity helps choose the best split.
- Tree visualization makes the model easy to explain.
- Limiting tree depth works like pruning and reduces overfitting.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the model:

```bash
python decision_tree_titanic.py
```

Generated outputs:

```text
outputs/trained_decision_tree_model.json
outputs/decision_tree_plot.svg
outputs/predictions_report.csv
outputs/accuracy_precision_report.txt
outputs/task7_decision_tree_report.txt
```

## Interview Questions And Answers

### 1. What is Gini Impurity?

Gini impurity measures how mixed the classes are inside a node.

If a node contains samples from only one class, Gini impurity is `0`, meaning the node is pure.

If a node contains mixed classes, Gini impurity is higher.

Formula:

```text
Gini = 1 - sum(p_i^2)
```

Where `p_i` is the probability of class `i` in that node.

Decision trees use Gini impurity to find the split that makes child nodes more pure.

### 2. Explain pruning in Decision Trees.

Pruning means reducing the size of a decision tree to avoid overfitting.

If a tree grows too deep, it can memorize training data instead of learning general patterns. This can make performance poor on new data.

Common pruning methods:

- limit maximum depth
- set minimum samples required to split
- set minimum samples per leaf
- remove branches that do not improve validation performance

In this task, `max_depth = 3` and `min_samples_split = 4` were used as pruning-style controls.

### 3. What is a decision tree?

A decision tree is a supervised machine learning algorithm that makes predictions using a tree-like structure.

It splits the data step by step based on feature conditions.

Example:

```text
if sex_encoded <= 0.5:
    check class/fare/age
else:
    predict survived
```

Each internal node is a decision rule, and each leaf node gives the final prediction.

### 4. Why are decision trees easy to interpret?

Decision trees are easy to interpret because their predictions are based on visible if-else rules.

We can trace a sample from the root node to a leaf node and understand why a prediction was made.

### 5. What is overfitting in decision trees?

Overfitting happens when a tree becomes too complex and learns noise from the training data.

Signs of overfitting:

- very high training accuracy
- low test accuracy
- many deep branches

Pruning and depth limits help reduce overfitting.

## Submission Notes

Create a new GitHub repository for Task 7 and upload:

- `README.md`
- `decision_tree_titanic.py`
- `requirements.txt`
- `data/titanic_decision_tree.csv`
- `outputs/trained_decision_tree_model.json`
- `outputs/decision_tree_plot.svg`
- `outputs/predictions_report.csv`
- `outputs/accuracy_precision_report.txt`
- `outputs/task7_decision_tree_report.txt`

Then paste the GitHub repository link in the given Google Form.
