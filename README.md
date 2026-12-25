# Iris Flower Classifier

A beginner machine-learning classification project using scikit-learn's built-in Iris dataset. It compares a simple majority-class baseline with K-Nearest Neighbours (KNN) and a Decision Tree.

## Files

- `iris_flower_classifier.ipynb` — complete notebook with data exploration, visualisation, model training, evaluation, and conclusion.

## How to run

### Google Colab
1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File → Upload notebook** and upload `iris_flower_classifier.ipynb`.
3. Select **Runtime → Run all**.
4. No dataset download is needed; the Iris dataset is included with scikit-learn. If Colab asks for a package, run `!pip install scikit-learn pandas matplotlib seaborn`.

### Run locally
Install the dependencies:

```bash
pip install scikit-learn pandas matplotlib seaborn jupyter
```

Then open the notebook:

```bash
jupyter notebook iris_flower_classifier.ipynb
```

## Dataset

The Iris dataset contains 150 flower samples, 4 numeric measurements, and 3 species:
- Setosa
- Versicolor
- Virginica

The notebook prints the feature/target shapes, species counts, and descriptive statistics, and plots sepal length against petal length coloured by species.

## Method

- Train/test split: 80% / 20%
- `random_state=42` for reproducibility
- `stratify=y` to preserve class proportions
- Baseline: `DummyClassifier(strategy="most_frequent")`
- KNN: `KNeighborsClassifier(n_neighbors=5)`
- Decision Tree: `DecisionTreeClassifier(random_state=42)`

The test set is kept separate and is used only for evaluation, not training.

## Results

| Model | Test accuracy |
|---|---:|
| Majority-class baseline | 0.333 |
| KNN (k=5) | 1.000 |
| Decision Tree | 0.933 |

### Confusion matrices

Rows are actual classes and columns are predicted classes, in this order: Setosa, Versicolor, Virginica.

**Majority-class baseline**
```text
[[10  0  0]
 [10  0  0]
 [10  0  0]]
```

**KNN (k=5)**
```text
[[10  0  0]
 [ 0 10  0]
 [ 0  0 10]]
```

**Decision Tree**
```text
[[10  0  0]
 [ 0  9  1]
 [ 0  1  9]]
```

## Conclusion

KNN and the Decision Tree substantially outperform the majority-class baseline on this held-out test set. The baseline only predicts the most common class and therefore cannot distinguish the three flower species. KNN is a strong choice for this dataset because nearby flowers in the four-feature measurement space tend to share the same species; the Decision Tree also performs well and offers rule-based predictions that are easier to explain. For this run, I would choose **KNN (k=5)** because it achieves the strongest test accuracy while remaining simple.

## Reproducibility

The notebook uses a fixed random seed and fixed model settings, so the results can be reproduced by running all cells from top to bottom.
