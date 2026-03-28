#!/usr/bin/env python3
"""Newton's method for root finding and optimization."""
import sys,math
def newton_root(f,df,x0,tol=1e-10,maxiter=100):
    x=x0
    for i in range(maxiter):
        fx=f(x);dfx=df(x)
        if abs(dfx)<1e-15: break
        x_new=x-fx/dfx
        if abs(x_new-x)<tol: return x_new,i+1
        x=x_new
    return x,maxiter
def newton_optimize(f,df,ddf,x0,tol=1e-10,maxiter=100):
    x=x0
    for i in range(maxiter):
        g=df(x);h=ddf(x)
        if abs(h)<1e-15: break
        x_new=x-g/h
        if abs(x_new-x)<tol: return x_new,f(x_new),i+1
        x=x_new
    return x,f(x),maxiter
def main():
    print("Root finding:")
    # sqrt(2) via x^2-2=0
    root,iters=newton_root(lambda x:x**2-2,lambda x:2*x,1.0)
    print(f"  sqrt(2) = {root:.15f} ({iters} iters, error={abs(root-math.sqrt(2)):.2e})")
    # cube root of 27
    root,iters=newton_root(lambda x:x**3-27,lambda x:3*x**2,3.5)
    print(f"  cbrt(27) = {root:.15f} ({iters} iters)")
    print("\nOptimization:")
    # Minimize x^4-3x^2+2
    xmin,fmin,iters=newton_optimize(lambda x:x**4-3*x**2+2,lambda x:4*x**3-6*x,lambda x:12*x**2-6,2.0)
    print(f"  min of x⁴-3x²+2: x={xmin:.6f}, f(x)={fmin:.6f} ({iters} iters)")
if __name__=="__main__": main()
