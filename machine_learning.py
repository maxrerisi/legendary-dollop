import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import make_classification
import pickle, os
from time import time as now
from xgboost import XGBClassifier
from math import prod

print(os.cpu_count())  # "Screenshot 2025-10-22 at 11.13.04 AM.png"

# region load data

if not os.path.exists("pkl/X.pkl") or not os.path.exists("pkl/y.pkl"):
    X, y = make_classification(
        5_000, 20, n_informative=5, n_redundant=5, random_state=42
    )
    with open("pkl/X.pkl", "wb") as fp:
        pickle.dump(X, fp)

    with open("pkl/y.pkl", "wb") as fp:
        pickle.dump(y, fp)

with open("pkl/X.pkl", "rb") as fp:
    X = pickle.load(fp)

with open("pkl/y.pkl", "rb") as fp:
    y = pickle.load(fp)


split = 4_000
X_train, y_train, X_test, y_test = X[:split], y[:split], X[split:], y[split:]
# endregion

search_space = {
    "seed": [42],
    "max_depth": [10, 50, 100],
    "alpha": [0.01, 0.05, 0.1],
    "objective": ["binary:logistic"],
    "eta": [0.1, 0.25, 0.5],
    # "gamma": [0.1, 0.5, 1, 5],
    # "max_leaves": [1, 10, 50],
}


def search(jobs):
    CV = 3
    size = prod([len(search_space[a]) for a in search_space])
    print(size * CV)  # number of tasks
    input("Ready? ")
    start = now()
    gs = GridSearchCV(
        XGBClassifier(), search_space, n_jobs=jobs, verbose=100, cv=CV
    )  # do the # of tasks using 'jobs' # of threads/tasks
    gs.fit(X_train, y_train)
    length = now() - start
    print(f"Total time: {length:.2f} s.")
    print(f"Time per iteration: {(length/size):.2f} s.")


search(1)
input("Next? ")
search(-1)

"""
Even though it should be a speed up of 11x, it isn't. It is a significant speed increase but is throttled by memory and bus speeds.
This is especially useful for lots of "heavy" operations where python processing time is minimized. Python is very slow, but packages like NumPy, Pandas, XGBoost, sklearn etc are usuall compiled in C/C++ which are much faster. So a slower calculation inside of the function is actually okay as it reduces the python overhead.

Example 1:
50 ms to load data
100 ms for calculation
100 times.
(50+100)*100=15 seconds if parallel. (divided by # threads)

50 ms to load
100 ms for calculation 100 times
50 + 100*100 = 10.05 seconds linearly.

Example 2:
50 ms to load 
10 s for calculation
10_000 times.
10.05*10_000 ~ 1.16 days. (divided by # threads). Just 4 threads cuts that to ~7 hours.

50 ms to load
10 s for calculation
10_000 times.
0.05 + 10*10_000 = 1.15 days. TOTAL.

"""
