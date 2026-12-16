# Machine Learning

Three notebooks about decision boundaries and evaluation on synthetic two-dimensional data:

1. [Perceptron](Perceptron.ipynb) traces updates to a decision boundary.
2. [Random linear classifier](Linear_Classifier.ipynb) compares randomly sampled boundaries.
3. [Train/test split and cross-validation](Classification_Train_Test.ipynb) selects the number of candidate boundaries with stratified cross-validation on the training partition, then evaluates the selected configuration once on the held-out test partition.

## Result

The seeded synthetic experiment selected **200 candidates** and classified **12 of 12 held-out examples** correctly. The data are generated two-dimensional features, not real cat or dog images. This small, linearly separable example is an educational demonstration, not a model benchmark.

## Run

Install NumPy, Matplotlib, and scikit-learn, then run each notebook from top to bottom. All three notebooks were verified cell-by-cell with a noninteractive plotting backend; they do not require external data.
