'''Programming Exercise: Temporal vs. Standard Cross-Validation

Background

When data has a temporal structure, the choice of cross-validation strategy matters. Standard k-fold CV shuffles data randomly, allowing the model to "see the future" from its training data. Walk-forward CV respects time order by always training on the past and testing on the future.

Your task is to compare these two strategies on time-series data with concept drift. Below is a Python code that generates such data and two unimplemented CV methods.

- Implement 5-fold CV with shuffling and report mean square error (MSE).
- Implement 5-fold walk-forward CV where:

    Fold 1: train on first 1/6, test on second 1/6
    Fold 2: train on first 2/6, test on third 1/6
    ...and so on

Run both methods and answer the following questions:

Reference: https://www.geeksforgeeks.org/machine-learning/time-series-cross-validation/

    Q1: Which method gives a higher MSE? Why?

        Results are: K-fold MSE: 10.141, Walk-forward MSE: 14.520. Walk-forward CV gives higher MSE, because the model is always trained on past data and 
        tested on future data. In this dataset, the noise level increases and the signal stregth decreases over time. This makes future data harder to predict. 
        The standard k-fold CV shuffles the data, so the time order is ignored. This is why it gives lower MSE values. 

    Q2: What does a large gap between the two methods tell you about the data?

        A large gap between the two methods shows that the data is different at different points in time. In this dataset, the relationship
        between X and Y becomes weaker and the noise increases over time. Because of this, patterns learned from earlier data do not work as well for later data.
        Simply put, at the beginning, y can be predicted quite accurately from X. At the end this becomes more difficult due to the noise and signal weakening. 
        
    Q3: If you were deploying this model to predict future values, which CV estimate would you trust? Why?

        I would trust the walk-forward CV, because it better reflects real-world scenarios. The standard CV uses "future" data for training, which is not
        possible in real-world. 

In addition, if you use any AI tools for doing the exercise, please also tell how.

    I used ChatGPT to debug my walk-forward CV implementation and to understand why it initially produced lower results that the standard CV.
    AI helped to find the incorrect indentation of the return statement. 

'''

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error

# --- Data generation (do not modify) ---
np.random.seed(42)
n = 600
t = np.arange(n)

X = np.zeros(n)
for i in range(1, n):
    X[i] = 0.95 * X[i-1] + np.random.normal(0, 1)

# Smooth drift using sigmoid centered at t=300
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

drift = sigmoid((t - 300) / 50)   # slowly transitions 0→1 around t=300

# Signal weakens, noise grows — both smoothly
signal_strength = 2.0 - 1.7 * drift   # smoothly: 2.0 → 0.3
noise_level     = 1.0 + 2.0 * drift   # smoothly: 1.0 → 3.0

Y = signal_strength * X + noise_level * np.random.normal(0, 1, n)

df = pd.DataFrame({'t': t, 'X': X, 'Y': Y})

# --- Model (do not modify) ---
model = KNeighborsRegressor(n_neighbors=10)


from sklearn.model_selection import KFold

def kfold_mse(df, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    X = df[['X']].values
    y = df['Y'].values
    
    mses = []
    
    # Split the data
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        # Calculate the mse values
        mse = mean_squared_error(y_test, preds)
        mses.append(mse)
    
    return np.mean(mses)

def walk_forward_mse(df, n_splits=5):
    # Your code here
    X = df[['X']].values
    y = df['Y'].values
    
    # Splits the data into 6 parts
    fold_size = len(df) // (n_splits + 1)
    mses = []
    
    for i in range(n_splits):
        # First the size of the train data is 1/6 
        # It increases in each loop
        train_end = fold_size * (i + 1)
        # Test data starts when train data ends (time order)
        test_start = train_end
        test_end = test_start + fold_size
        
        X_train = X[:train_end]
        y_train = y[:train_end]
                
        X_test = X[test_start:test_end]
        y_test = y[test_start:test_end]
                
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
                
        mse = mean_squared_error(y_test, preds)
        mses.append(mse)
    
    return np.mean(mses)

mse_kfold = kfold_mse(df)
print(f"K-fold MSE: {mse_kfold:.3f}")

mse_walk = walk_forward_mse(df)
print(f"Walk-forward MSE: {mse_walk:.3f}")


