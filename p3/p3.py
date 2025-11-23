import sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler



def main():


    # Generate synthetic data using a normal distribution
    num_points = 5000
    np.random.seed(num_points)
    
    blood_pressure = np.random.normal(120, 20, num_points) # mm Hg
    cholesterol = np.random.normal(200, 40, num_points) # cholesterol in mg/dL

    labels = np.array([1 if (bp > 130 or bp<=80 or chol<=60 or chol > 240) else 0 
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

    # default relu activation function
    # first hidden neural layer has 5 neurons, second hidden layer has 2 neurons
    # lbfgs is an optimizer in the family of quasi-Newton methods - fast and high quality on small data sets
    # alpha is the weight decay penalty
    mlp_classifier = MLPClassifier(solver = 'lbfgs', alpha=1e-3, hidden_layer_sizes = (5,3), random_state = 1, max_iter=800)

    scaler = StandardScaler()
    # scaler will standardize features so that they have mean=0 and standard deviation=1
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = mlp_classifier.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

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
    num_correct =0
    num_incorrect =0
    for (bp, chol), label, actual in zip(X_test.values, y_pred, y_test.values):
        if label==actual:
            marker = 'o'
            num_correct +=1
        else:
            marker = 'x'
            num_incorrect +=1

        if label==1:
            plt.scatter(bp, chol, color='red', marker=marker)
        elif label==0:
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

    print(f"Trained model accuracy: {num_correct/(num_correct+num_incorrect)}:")

    plt.show()

    

if __name__ == "__main__":
    main()
