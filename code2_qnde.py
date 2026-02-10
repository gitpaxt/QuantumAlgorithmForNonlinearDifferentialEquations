# --------------------------------------------------------------------------------
# This code is an implementation of the algorithm described in Quantum algorithm
# for nonlinear differential equations by Lloyd, De Palma et al.:
#   
# https://doi.org/10.48550/arXiv.2011.06571
#
# The goal is to empirically find the number n of copies sufficient to solve a
# typical nonlinear ODE such as dx/dt = -x^3.
#
# This work is also presented in the Ph.D. Thesis of the author of the code.
# --------------------------------------------------------------------------------

import time
import math
from flint import arb
from flint import ctx
import numpy as np
import pickle

# --------------------------------------------------------------------------------
# Setting time, select print option
# --------------------------------------------------------------------------------
start_time = time.time()
timestr = time.strftime("%Y%m%d-%H%M%S")
PRINT = False

# --------------------------------------------------------------------------------
# We decide whether to use delta_2 from the analytical constant that uses the x
# predicted x_2 (C_ANALYTICAL), the analytical constant that uses the solution
# x_0 (C_ANALYTICAL_SOL), or with the calculated constant that solves the second
# degree equation (C_CALCULATED) or whether not to normalize (C_ZERO).
# --------------------------------------------------------------------------------
C_ANALYTICAL = 1 
C_ANALYTICAL_SOL = 2 
C_CALCULATED = 3 
C_ZERO = 4 

c_mode = C_ANALYTICAL

if c_mode == C_ANALYTICAL:
    s_c_mode = "C_ANALYTICAL"
elif c_mode == C_ANALYTICAL_SOL:
    s_c_mode = "C_ANALYTICAL_SOL"
elif c_mode == C_CALCULATED:
    s_c_mode = "C_CALCULATED"
    print("Error: c_mode = C_CALCULATED is not supported in Code 2, as there are no shortcuts to calculate delta 2. Use Code 1", flush=True)
elif c_mode == C_ZERO:
    s_c_mode = "C_ZERO"
else:
    print("Error: c_mode assent", flush=True)
    exit()

# --------------------------------------------------------------------------------
# Setting the precision
# --------------------------------------------------------------------------------
ctx.dps = 1024

# --------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------
x0 = 0.6
T = 1.0
dt = 0.001
nT = int(T/dt)

# --------------------------------------------------------------------------------
# We perform many simulations for different values of n, which is the number of
# copies of the input of each simulation (see the paper cited in the header).
# --------------------------------------------------------------------------------
ns = [2,4,8,16,32,64,128,256]

preds=[]
mtss=[]
delta2ss=[]

for n in ns:
    pred = []
    mts = []
    delta2s = []
    print("Beginning of simulation of n = ", n)
    y0 = x0**2
    y = x0**2
    if c_mode == C_ANALYTICAL:
        delta2 = 0
    
    for nt in range(nT+1):
        mt = nt * dt
        mts.append(mt)
        u_num = 0
        u_den = 0
        t = nt*dt
        A_value = -1/2. * 2
        delta1 = t*A_value
        alpha = (1-x0**2) / (2*x0**2)
        factor = +1.
        
        if c_mode == C_ANALYTICAL:
            delta2 += -1*dt*(A_value)*(y**2)/(1 - y)**2
        elif c_mode == C_ANALYTICAL_SOL:
            delta2 = 2*0.125*(-1./(t+alpha) + 1./alpha)
        
        for k in range(1,n+1):
            # --------------------------------------------------------------------------------
            # u_num (also called alpha in the Ph.D. Thesis)
            # --------------------------------------------------------------------------------
            u_num += arb(math.factorial(n-1)) / arb((math.factorial(k-1)) * arb(math.factorial(n-k))) * x0**(2*k) *(1-x0**2)**(n-k) * math.exp(k*(k-1)*delta1/n + (n-k)*(n-k-1)*delta2/n)
            pass
        for k in range(n):
            # --------------------------------------------------------------------------------
            # u_den (also called gamma in the Ph.D. Thesis)
            # --------------------------------------------------------------------------------
            u_den += arb(math.factorial(n-1)) / arb((math.factorial(k)) * arb(math.factorial(n-k-1))) * x0**(2*k) *(1-x0**2)**(n-k) * math.exp(k*(k-1)*delta1/n + (n-k)*(n-k-1)*delta2/n)
            pass
        u = u_num / u_den
        y = u / (u+1)
        x = y.sqrt()
        pred.append(x)
        delta2s.append(delta2)
    preds.append(pred)
    mtss.append(mts)
    delta2ss.append(delta2s)

# --------------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------------
t = np.linspace(0, T, nT+1)
dense_t = np.linspace(0, T, (nT+1))
solutions_analytic = 1/np.sqrt(2*dense_t+1./(x0**2))

preds_t_s = []
for index in range (len(mtss)):
    preds_f = [float(x.real) for x in preds[index]]
    preds_t_s.append(preds_f)

delta2ss_t_s = []
for index in range (len(mtss)):
    delta2ss_f = [float(x.real) for x in delta2ss[index]]
    delta2ss_t_s.append(delta2ss_f)
    if PRINT:
        print("len(delta2ss_f)", len(delta2ss_f), " len(mtss[index])", len(mtss[index]))

filename = "data_analytic_" + s_c_mode + "_" + timestr + ".plk"
with open(filename, "wb") as f:
    pickle.dump({"preds": preds_t_s, "mtss": mtss, "ns": ns, "T": T, "dt": dt, "dps": ctx.dps, "c_calculated_integss_t_s": delta2ss_t_s}, f)

# --------------------------------------------------------------------------------
# Time stamp for file name
# --------------------------------------------------------------------------------
if PRINT:
    print(preds)
end_time = time.time()
duration = end_time - start_time
if PRINT:
    print(f"CRPT Tot Duration: {duration:.4f} seconds", flush=True)

