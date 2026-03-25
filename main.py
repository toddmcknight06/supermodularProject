import numpy as np
from amplpy import AMPL
import pandas as pd 

#Defined as a constant
DELTA = 0.01
N = 200
EPSILON = 10**-3



#This function creates the random variables F, d, b, and a as described in the paper
def create_parameters(rho, r, n, delta, omega):
    mask = np.random.random((n, r)) >= 0.8
    E = np.where(mask, np.random.uniform(0, 1, (n, r)), 0)
    G = np.random.uniform(rho, 1, (r, r))
    F = E @ G

    v = np.trace(F @ F.T)/n
    d_squared = np.random.uniform(0, v*delta, (n,))
    d = np.sqrt(d_squared)

    b = np.random.uniform(0.25,0.75,(n,))*np.sqrt(np.diag(F @ F.T) + d**2)

    #Note that e'b is the same as the sum of the element of b
    a = np.full((n,), omega * np.sum(b)/n)

    return F, d, b, a

def solve_basic(F, d, b, a, n, r):
    basic = AMPL()
    basic.eval("""
                set N;
                set R;

                param F{N,R};
                param a{N};
                param b{N};
                param d{N};
                param beta;

                var x{N} binary;
                var y{N} >=0;
                var q{R};

                minimize z:
                    sum{j in R} q[j]*q[j] + sum{i in N} d[i]*y[i]*d[i]*y[i];
            
                subject to 36b {j in R}:
                    q[j] = sum{i in N} F[i,j]*y[i];

                subject to 35b:
                    sum{n in N} y[n] = 1;
            
                subject to 35c:
                    sum{i in N} b[i]*y[i]-a[i]*x[i] >= beta;
            
                subject to 35d {i in N}:
                    y[i]<=x[i];
            """)
    
    basic.set["F"] = {(i+1, j+1): F[i,j] for i in range(n) for j in range(r)}
    basic.set["a"] = dict(enumerate(a,1)) #Claude says assinging the numpy object directly is unstable
    basic.set["b"] = dict(enumerate(b,1))
    basic.set["d"] = dict(enumerate(d,1))
    basic.set["beta"] = sum(b)/n

    basic.solve(solver = "gurobi", nonconvex = 2)
    x_bar = np.array([basic.var["x"][i+1].value() for i in range(n)])
    y_bar = np.array([basic.var["y"][i+1].value() for i in range(n)])

    return x_bar,y_bar




def solve_perspective(F, d, b, a, n, r):
    perspective = AMPL()
    perspective.eval("""
                set N;
                set R;

                param F{N,R};
                param a{N};
                param b{N};
                param d{N};
                param beta;

                var x{N} binary;
                var y{N} >=0;
                var q{R};
                var p{N}>=0;

                minimize z:
                    sum{j in R} q[j]*q[j] + sum{i in N} d[i]*d[i]*p[i];
            
                subject to 37b {j in R}:
                    q[j] = sum{i in N} F[i,j]*y[i];
                    
                subject to 37c {i in N}
                    y[i]*y[i]<=p[i]*x[i]

                subject to 35b:
                    sum{n in N} y[n] = 1;
            
                subject to 35c:
                    sum{i in N} b[i]*y[i]-a[i]*x[i] >= beta;
            
                subject to 35d {i in N}:
                    y[i]<=x[i];
            """)
    
    perspective.set["F"] = {(i+1, j+1): F[i,j] for i in range(n) for j in range(r)}
    perspective.set["a"] = dict(enumerate(a,1)) #Claude says assinging the numpy object directly is unstable
    perspective.set["b"] = dict(enumerate(b,1))
    perspective.set["d"] = dict(enumerate(d,1))
    perspective.set["beta"] = sum(b)/n

    perspective.solve(solver = "gurobi", nonconvex = 2)
    x_bar = np.array([perspective.var["x"][i+1].value() for i in range(n)])
    y_bar = np.array([perspective.var["y"][i+1].value() for i in range(n)])

    return x_bar,y_bar
    

#Use two seperate methods for solving general vs all positive case    
def solve_supermodular_general(F, d, b, a, n, r):
    supermodular = AMPL()
    supermodular.eval("""
                set N;
                set R;

                param F{N,R};
                param a{N};
                param b{N};
                param d{N};
                param beta;

                var x{N} binary;
                var y{N} >=0;
                var p{N}>=0;
                var t{R} >=0;


                minimize z:
                    sum{j in R} t[j] + sum{i in N} d[i]*d[i]*p[i];
            
                subject to 38b {j in R}:
                    sum{i in N}(F[i,j]*y[i])^2  <=t[j];
                    #Double check if I'm supposed to use ** or ^
                      
                subject to 38c {i in N}:
                    y[i]*y[i]<=p[i]*x[i];

                subject to 35b:
                    sum{n in N} y[n] = 1;
            
                subject to 35c:
                    sum{i in N} b[i]*y[i]-a[i]*x[i] >= beta;
            
                subject to 35d {i in N}:
                    y[i]<=x[i];
            """)
    supermodular.set["F"] = {(i+1, j+1): F[i,j] for i in range(n) for j in range(r)}
    supermodular.set["a"] = dict(enumerate(a,1)) #Claude says assinging the numpy object directly is unstable
    supermodular.set["b"] = dict(enumerate(b,1))
    supermodular.set["d"] = dict(enumerate(d,1))
    supermodular.set["beta"] = sum(b)/n

    #Step 1, solve convex relaxation of supermodular
    supermodular.var["x"].set_bounds(0, 1)  # relax binary
    supermodular.solve(solver = "gurobi", nonconvex = 2)
    x_bar = np.array([supermodular.var["x"][i+1].value() for i in range(n)])
    y_bar = np.array([supermodular.var["y"][i+1].value() for i in range(n)])
    t_bar = np.array([supermodular.var["t"][j+1].value() for j in range(r)]) 

    total_cuts = 0
    for j in range(r):
        N_plus = [i for i in range(n) if F[i,j]>=0]
        N_minus= [i for i in range(n) if F[i,j] < 0]
        best_L, best_U, v_j = seperation_general(x_bar,y_bar,t_bar,N_plus, N_minus)
        if (t_bar[j]<EPSILON and (v_j-t_bar[j])>EPSILON 
            or t_bar[j]>=EPSILON and (v_j-t_bar[j])/t_bar[j]>EPSILON):
            add_cut()#not defined yet will come later
            total_cuts = total_cuts+1
            if total_cuts>=3*r:
                break






def seperation_general(x_bar, y_bar, t_bar, N_plus, N_minus):
    #N_plus and #N_minus are lists of inices
    #Verify that y(N+)>=y(N-)
    N_plus_sum = sum(y[i] for i in N_plus)
    N_minus_sum = sum(y[i] for i in N_minus)
    if N_plus_sum<N_minus_sum:
        temp = N_plus
        N_plus = N_minus
        N_minus = temp

    N_plus = np.array(N_plus)  

    ratios = np.where(x_bar[N_plus] > 1e-6, 
                  y_bar[N_plus] / x_bar[N_plus], 
                  np.inf)

    sorted_N_plus = N_plus[np.argsort(ratios)]

    best_violation = 0
    best_rhs = -np.inf
    best_L, best_U = None,None

    #Iterate over all possible k1, k2 values
    for k1 in range(len(sorted_N_plus)+1):
        for k2 in range(k1+1,len(sorted_N_plus)+1):
                L = sorted_N_plus[:k1]
                U = sorted_N_plus[k2-1:] #U includes value at k2
                rhs = satisfies_conditions_22(x_bar,y_bar,L,U,N_minus, sorted_N_plus)
                violation = rhs - t_bar #t_bar is supposed to be bigger than rhs

                if violation>best_violation:
                    best_violation = violation
                    best_rhs = rhs
                    best_L, best_U = L, U

    return best_L, best_U, best_rhs



#Returns rhs of 23 if all conditions of 22 are satisfied and -inf otherwise
def satisfies_conditions_22(x_bar, y_bar, L, U, N_plus, N_minus):
    """
    Checks conditions (22) for given L, U, N_plus, N_minus.
    Returns rhs of (23) if all conditions satisfied, -inf otherwise.
    """
    EPS = 1e-6
    
    # Compute R = N+ \ (L union U)
    L_set = set(L)
    U_set = set(U)
    R = [i for i in N_plus if i not in L_set and i not in U_set]
    
    # Precompute sums
    y_L = sum(y_bar[i] for i in L)
    y_U = sum(y_bar[i] for i in U)
    y_N_minus = sum(y_bar[i] for i in N_minus)
    x_N_plus_not_L = sum(x_bar[i] for i in N_plus if i not in L_set)
    x_U = sum(x_bar[i] for i in U)
    
    # Condition 22a: 1 - x(N+ \ L) >= 0
    denom_L = 1 - x_N_plus_not_L
    if denom_L < -EPS:
        return -np.inf
    denom_L = max(denom_L, EPS)  # avoid division by zero
    
    # Condition 22d: y(U) - y(N-) >= 0
    y_U_minus_N_minus = y_U - y_N_minus
    if y_U_minus_N_minus < -EPS:
        return -np.inf
    
    # Condition 22g: y(L)/denom_L < (y(U) - y(N-))/x(U)
    if x_U < EPS:
        return -np.inf
    denom_U = x_U
    threshold_L = y_L / denom_L
    threshold_U = y_U_minus_N_minus / denom_U
    if threshold_L >= threshold_U - EPS:
        return -np.inf
    
    # Condition 22b: threshold_L < y_i/x_i for all i in N+ \ L
    for i in N_plus:
        if i not in L_set:
            if x_bar[i] < EPS:
                continue  # x_bar[i] ~ 0 means ratio is inf, condition satisfied
            if threshold_L >= y_bar[i]/x_bar[i] - EPS:
                return -np.inf
    
    # Condition 22e: threshold_U > y_i/x_i for all i in N+ \ U
    for i in N_plus:
        if i not in U_set:
            if x_bar[i] < EPS:
                return -np.inf  # ratio is inf, condition 22e violated
            if threshold_U <= y_bar[i]/x_bar[i] + EPS:
                return -np.inf
    
    # All conditions satisfied - compute rhs of (23)
    rhs = y_L**2 / denom_L
    rhs += sum(y_bar[i]**2 / x_bar[i] for i in R if x_bar[i] > EPS)
    rhs += y_U_minus_N_minus**2 / denom_U
    
    return rhs

            


    


