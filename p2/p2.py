import sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures



def main():


    np.random.seed(200)
    num_points = 200
    blood_pressure = np.random.normal(120, 12, num_points) # mm Hg
    cholesterol = np.random.normal(200, 30, num_points) # cholesterol in mg/dL

    labels = np.array([1 if (bp > 130 or chol > 240) else 0 
                   for bp, chol in zip(blood_pressure, cholesterol)])

    # Introduce random error (flip 10% of the labels)
    noise_rate = 0.1
    n_noisy = int(noise_rate * len(labels))
    flip_idx = np.random.choice(len(labels), size=n_noisy, replace=False)

    labels_noisy = labels.copy()
    labels_noisy[flip_idx] = 1 - labels_noisy[flip_idx]


    df = pd.DataFrame({
        "blood_pressure": blood_pressure,
        "cholesterol": cholesterol,
        "label": labels_noisy
    })

    # Features and labels
    X = df[["blood_pressure", "cholesterol"]]
    y = df["label"]

    # 20% of data will be used as test set the remaining 80% as training set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    clf = LogisticRegression(max_iter=500).fit(X_poly, y_train)
    y_pred = clf.predict(X_test_poly)

    plt.figure() # create figure for training data
    # plot training data points
    for (bp, chol), label in zip(X_train.values, y_train.values):
        if label==1:
            plt.scatter(bp, chol, color='red', marker='o')
        elif label==0:
            plt.scatter(bp, chol, color='blue', marker='o')
    
    plt.xlabel("Blood Pressure (mm Hg)")
    plt.ylabel("Cholesterol (mg/dL)")
    plt.title("Blood Pressure vs Cholesterol Classification for Training Data")
    # create legend
    plt.scatter([], [], color='red', marker='o', label='At Risk')
    plt.scatter([], [], color='blue', marker='o', label='Not At Risk')
    plt.legend()

    plt.figure() # create figure for predicted data
    for (bp, chol), label, actual in zip(X_test.values, y_pred, y_test.values):
        if label==1:
            marker = 'o' if label==actual else 'x'  # circle if correct, square if incorrect
            plt.scatter(bp, chol, color='red', marker=marker)
        elif label==0:
            marker = 'o' if label==actual else 'x'  # circle if correct, square if incorrect
            plt.scatter(bp, chol, color='blue', marker=marker)
    plt.xlabel("Blood Pressure (mm Hg)")
    plt.ylabel("Cholesterol (mg/dL)")
    plt.title("Blood Pressure vs Cholesterol Classification for Predicted Data")
    

    # create legend
    plt.scatter([], [], color='red', marker='o', label='At Risk - correct')
    plt.scatter([], [], color='red', marker='x', label='At Risk - incorrect')
    plt.scatter([], [], color='blue', marker='o', label='Not At Risk - correct')
    plt.scatter([], [], color='blue', marker='x', label='Not At Risk - incorrect')
    plt.legend()

    plt.show()

if __name__ == "__main__":
    main()

