from scipy.integrate import quad
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

def integrate_mc(fun, a, b, num_points=10000):
    t0 = datetime.now()
    x = np.linspace(a, b, 2000)
    max_idx = np.argmax(fun(x))
    max_val = fun(x)[max_idx]
    
    rand_x = np.random.uniform(a, b, num_points)
    rand_y = np.random.uniform(0, max_val, num_points)
    rand_points = np.column_stack((rand_x, rand_y))

    n_below = 0
    for point in rand_points:
        if point[1] <= fun(point[0]):
            n_below += 1
 
    t2 = datetime.now()
    return ((n_below / num_points) * (b - a) * max_val), t2 - t0

def integrate_vectorized(fun, a, b, num_points=10000):
    t0 = datetime.now()
    x = np.linspace(a, b, 2000)
    max_idx = np.argmax(fun(x))
    max_val = fun(x)[max_idx]
    
    rand_x = np.random.uniform(a, b, num_points)
    rand_y = np.random.uniform(0, max_val, num_points)
    diff_y = rand_y - fun(rand_x)
    n_below = np.sum(diff_y <= 0)

    t1 = datetime.now()

    return ((n_below / num_points) * (b - a) * max_val), t1 - t0

def main():
    test_fun = lambda x: x**2
    a= 0
    b = 20
    expected, error = quad(test_fun, a, b)

    mc_result, mc_time = integrate_mc(test_fun, a, b)
    vec_result, vec_time = integrate_vectorized(test_fun, a, b)

    print(f"Monte carlo integral: {mc_result} (time: {mc_time})")
    print(f"Vectorized monte carlo integral: {vec_result} (time: {vec_time})")
    print(f"The integral should be: {expected} +/- {error}")

if __name__ == "__main__":
    main()
