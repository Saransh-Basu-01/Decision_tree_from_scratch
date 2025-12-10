# Decision Tree Classifier from Scratch

This is a **simple implementation of a Decision Tree classifier** in Python using only `NumPy` and standard libraries. The code demonstrates how a decision tree works internally without using any machine learning libraries like `sklearn`.  

---

## Features

- Supports **classification tasks**
- Handles **feature selection** and **threshold splitting**
- Builds tree **recursively** until stopping criteria
- Calculates **entropy** and **information gain** to choose best splits
- Can limit **maximum depth** and **minimum samples per split**
- Supports **random feature selection** for Random Forest-style behavior

---

## Files

- `decision_tree.py` → Contains the `Node` and `DecisionTree` classes
- Example usage code can be added at the bottom of this file or in a separate `main.py`

---

## How It Works

### 1. Node Class
- Represents a node in the tree
- Has **feature**, **threshold**, **left child**, **right child**, and **value**
- Leaf nodes store the **predicted class value**
- `*value=None` ensures the value must be passed as a keyword for leaf nodes

---

### 2. DecisionTree Class

#### Fit
- `fit(X, y)` grows the tree starting from the root
- Determines number of features to consider per split (`self.n_features`)

#### Grow Tree
- `_grow_tree(X, y, depth)` recursively builds the tree:
  - Checks **stopping criteria**:
    - Max depth reached
    - Node is pure (all labels the same)
    - Too few samples
  - If stopping, creates a **leaf node**
  - Otherwise, finds **best feature and threshold** to split

#### Best Split
- `_best_split(X, y, feat_idxs)`:
  - Loops over features and all unique values (thresholds)
  - Calculates **information gain** for each
  - Returns **feature and threshold with highest gain**

#### Information Gain
- `_information_gain(y, X_column, threshold)`:
  - Computes **entropy of parent**
  - Splits data into **left** and **right**
  - Calculates **weighted child entropy**
  - Returns **gain = parent_entropy - child_entropy**

#### Split Function
- `_split(X_column, split_thresh)`:
  - Returns **indices of samples** that go left (`≤ threshold`) and right (`> threshold`)

---

### 3. Prediction
- `predict(X)` traverses the tree for each sample
- `_traverse_tree(x, node)` recursively:
  - Checks if node is **leaf** → returns value
  - Otherwise follows left/right child based on feature threshold

---

## Example Usage

```python
import numpy as np
from decision_tree import DecisionTree

# Sample dataset
X = np.array([[2, 3], [1, 5], [4, 2], [3, 4]])
y = np.array([0, 0, 1, 1])

# Create and train tree
tree = DecisionTree(max_depth=3)
tree.fit(X, y)

# Make predictions
predictions = tree.predict(X)
print(predictions)
