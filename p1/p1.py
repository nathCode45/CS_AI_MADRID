import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

def main():
    x,y = generate_fc_data()

    # Plot data
    plt.scatter(x, y, marker='o')
    


    # Must reshape for sklearn
    x= [[xi] for xi in x]
    y = [[yi] for yi in y]
    reg = LinearRegression().fit(x, y)
    coef = reg.coef_
    intercept = reg.intercept_
    print(f"Linear regression score: {reg.score(x, y)}")
    print(f"Linear regression coefficients: {coef}, intercept: {intercept}")

    x_line = np.linspace(min(x), max(x), 100).reshape(-1, 1)
    y_line = coef*x_line + intercept
    plt.plot(x_line, y_line, color='red', label='Regression Line')

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Regression Data")
    plt.legend()
    plt.show()



def generate_fc_data():
    x = np.arange(start=1, stop=60, step=1)
    y = x*0.7 + 60 + np.random.uniform(-5.9, 5.9, size=x.shape)

    return x,y
    


if __name__ == "__main__":
    main()