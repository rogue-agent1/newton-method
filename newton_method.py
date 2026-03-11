#!/usr/bin/env python3
"""Newton's method — root finding and optimization."""
import sys, math

def newton(f, df, x0, tol=1e-12, max_iter=100):
    x = x0; history = [(0, x, f(x))]
    for i in range(1, max_iter + 1):
        fx = f(x); dfx = df(x)
        if abs(dfx) < 1e-15: break
        x = x - fx / dfx
        history.append((i, x, f(x)))
        if abs(f(x)) < tol: break
    return x, history

def newton_optimize(f, df, ddf, x0, tol=1e-12, max_iter=100):
    """Find minimum using Newton's method on derivative."""
    return newton(df, ddf, x0, tol, max_iter)

if __name__ == "__main__":
    # Find sqrt(2)
    f = lambda x: x**2 - 2
    df = lambda x: 2*x
    root, hist = newton(f, df, 1.0)
    print(f"sqrt(2) = {root:.15f}")
    print(f"  math.sqrt(2) = {math.sqrt(2):.15f}")
    print(f"  Converged in {len(hist)-1} iterations")
    for i, x, fx in hist:
        print(f"    [{i}] x={x:.15f} f(x)={fx:.2e}")

    # Find cube root of 27
    f2 = lambda x: x**3 - 27
    df2 = lambda x: 3*x**2
    root2, _ = newton(f2, df2, 3.5)
    print(f"\ncbrt(27) = {root2:.15f}")

    # Find root of cos(x) - x
    f3 = lambda x: math.cos(x) - x
    df3 = lambda x: -math.sin(x) - 1
    root3, _ = newton(f3, df3, 0.5)
    print(f"cos(x)=x: x = {root3:.15f}")
