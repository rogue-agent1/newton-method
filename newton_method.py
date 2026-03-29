#!/usr/bin/env python3
"""newton_method - Newton-Raphson root finding and optimization."""
import sys, math

def find_root(f, df, x0, tol=1e-10, max_iter=100):
    x = x0
    for i in range(max_iter):
        fx = f(x)
        if abs(fx) < tol:
            return x, i + 1
        dfx = df(x)
        if abs(dfx) < 1e-15:
            raise ValueError("Zero derivative")
        x = x - fx / dfx
    return x, max_iter

def find_root_numerical(f, x0, h=1e-8, tol=1e-10, max_iter=100):
    x = x0
    for i in range(max_iter):
        fx = f(x)
        if abs(fx) < tol:
            return x, i + 1
        df = (f(x + h) - f(x - h)) / (2 * h)
        if abs(df) < 1e-15:
            raise ValueError("Zero derivative")
        x = x - fx / df
    return x, max_iter

def sqrt_newton(n, tol=1e-12):
    if n < 0:
        raise ValueError("Negative input")
    if n == 0:
        return 0.0
    x = n
    while True:
        x_new = 0.5 * (x + n / x)
        if abs(x_new - x) < tol:
            return x_new
        x = x_new

def test():
    # x^2 - 4 = 0 => x = 2
    root, iters = find_root(lambda x: x**2 - 4, lambda x: 2*x, 3.0)
    assert abs(root - 2.0) < 1e-9
    # cos(x) = 0 => x = pi/2
    root2, _ = find_root(lambda x: math.cos(x), lambda x: -math.sin(x), 1.0)
    assert abs(root2 - math.pi/2) < 1e-9
    # numerical derivative
    root3, _ = find_root_numerical(lambda x: x**3 - 27, 2.0)
    assert abs(root3 - 3.0) < 1e-6
    # sqrt
    assert abs(sqrt_newton(144) - 12.0) < 1e-9
    assert abs(sqrt_newton(2) - math.sqrt(2)) < 1e-9
    print("OK: newton_method")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test()
    else:
        print("Usage: newton_method.py test")
