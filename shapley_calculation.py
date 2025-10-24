import pickle, os, shap
from sklearn.datasets import make_classification
from xgboost import XGBClassifier
from time import time as now
import numpy as np

for file in os.listdir("shaps"):
    os.remove(f"shaps/{file}")

try:
    os.mkdir("shaps")
except FileExistsError:
    pass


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
X_train, y_train, X_test, y_test = (
    np.array(X_train),
    np.array(y_train),
    np.array(X_test),
    np.array(y_test),
)
# endregion


# region load model
if not os.path.exists("pkl/model.pkl"):
    model = XGBClassifier(seed=42).fit(X_train, y_train)

    with open("pkl/model.pkl", "wb") as fp:
        pickle.dump(model, fp)

with open("pkl/model.pkl", "rb") as fp:
    model = pickle.load(fp)


# endregion
def manual():
    start = now()
    exp = shap.PermutationExplainer(model.predict, X_test, seed=42)
    out = exp(X_test, max_evals=1000)
    return now() - start


def shaps_from_i(i):
    prnt = False
    if prnt:
        print("START ", i)
    start = now()
    out = {}
    exp = shap.PermutationExplainer(model.predict, X_test, seed=42)
    out = exp(np.array([X_test[i]]), max_evals=1000, silent=True).values
    if prnt:
        print(
            "END ",
            i,
            #   , (now() - start)
        )
    return i, now() - start, out


if __name__ == "__main__":
    print(f"Manual time: {manual()}")

    START = now()
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(max_workers=11) as ex:
        futures = [ex.submit(shaps_from_i, i) for i in range(X_test.shape[0])]
        for fut in as_completed(futures):
            idx, time, out = fut.result()
            with open(f"shaps/{idx}.pkl", "wb") as file:
                pickle.dump(out, file)
            with open("shap-speed.txt", "a") as fp:
                fp.write(f"{idx},{time}\n")
    print(now() - START)


# Real implementation: "/Users/maxrerisi/Documents/ASR/Miller/Code/model_training/batch-shap.py"
