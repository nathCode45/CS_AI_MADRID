import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn import preprocessing


def main():
    bc_data = load_breast_cancer(as_frame=True)
    print(bc_data.feature_names)
    print(bc_data.target_names)
    print(bc_data.frame.head())

    bc_data_df = bc_data.frame

    X = bc_data_df[bc_data.feature_names]
    y = bc_data_df["target"]

    

    # 20% of data will be used as test set the remaining 80% as training set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = preprocessing.StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)



    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    clf = LogisticRegression().fit(X_poly, y_train)
    y_pred = clf.predict(X_test_poly)

    plt.figure()

    print(f"X_train: {X_train}")

    mean_radius_idx = list(bc_data.feature_names).index("mean radius")
    mean_texture_idx = list(bc_data.feature_names).index("mean texture")


    for mean_radius, mean_texture, label in zip(X_train[mean_radius_idx], X_train[mean_texture_idx], y_train.values):
        if label==1:
            plt.scatter(mean_radius, mean_texture, color='red', marker='o')
        elif label==0:
            plt.scatter(mean_radius, mean_texture, color='blue', marker='o')
    plt.title("Breast Cancer Data Training Set")
    plt.xlabel("Mean Radius")
    plt.ylabel("Mean Texture")

    plt.scatter([],[], color = 'red', marker='o', label = 'Malignant')
    plt.scatter([],[], color = 'blue', marker = 'o', label = 'Benign')
    plt.legend()

    plt.figure()
    for mean_radius, mean_texture, label, actual in zip(X_test[mean_radius_idx], X_test[mean_texture_idx], y_pred, y_test.values):
        if label==1:
            marker = 'o' if label==actual else 'x'
            plt.scatter(mean_radius, mean_texture, color='red', marker = marker)
        elif label==0:
            marker = 'o' if label==actual else 'x'
            plt.scatter(mean_radius, mean_texture, color = 'blue', marker = marker)

    plt.title("Breast Cancer Data Predictions based on Test Data")
    plt.xlabel("Mean Radius")
    plt.ylabel("Mean Texture")

    plt.scatter([],[], color = 'red', marker='o', label = 'Malignant - correct')
    plt.scatter([],[], color = 'red', marker='x', label = 'Malignant - incorrect')
    plt.scatter([],[], color = 'blue', marker = 'o', label = 'Benign - correct')
    plt.scatter([],[], color = 'blue', marker = 'x', label = 'Benign - incorrect')
    plt.legend()



    plt.show()





if __name__ == "__main__":


    main()