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

import numpy as np
import math
import matplotlib.pyplot as plt
from sympy import Symbol, solve
import time
import pickle
from flint import arb_mat
from flint import arb
import sys
from mpmath import *
from flint import ctx
from flint import *

# --------------------------------------------------------------------------------
# Setting time, select print option
# --------------------------------------------------------------------------------
start_time = time.time()
partial_start_time = start_time
PRINT = True

# --------------------------------------------------------------------------------
# Setting the precision
# --------------------------------------------------------------------------------
ctx.dps = 16384

# --------------------------------------------------------------------------------
# Setting simulation parameters
# --------------------------------------------------------------------------------
RESCALING_RATIO = 1.
x_0 = 0.6       # initial condition of the ODE
M = 1.          # upper bound on the function.
T = 1.          # time of simulation
dt = 0.001      # time step
nT = int(T/dt)  # number of time steps

# --------------------------------------------------------------------------------
# We decide whether to normalize with the analytical constant that uses the x
# predicted x_2 (C_ANALYTICAL), the analytical constant that uses the solution
# x_0 (C_ANALYTICAL_SOL), or with the calculated constant that solves the second
# degree equation (C_CALCULATED) or whether not to normalize (C_ZERO).
# --------------------------------------------------------------------------------
C_ANALYTICAL = 1
C_ANALYTICAL_SOL = 2
C_CALCULATED = 3
C_ZERO = 4

c_mode = C_CALCULATED

if c_mode == C_ANALYTICAL:
    s_c_mode = "C_ANALYTICAL"
elif c_mode == C_ANALYTICAL_SOL:
    s_c_mode = "C_ANALYTICAL_SOL"
elif c_mode == C_CALCULATED:
    s_c_mode = "C_CALCULATED"
elif c_mode == C_ZERO:
    s_c_mode = "C_ZERO"
else:
    print("Error: c_mode assent", flush=True)
    exit()

# --------------------------------------------------------------------------------
# Setting plot options
# --------------------------------------------------------------------------------
SHOW_IMG = True

FLOAT_PREC = 30

def rainbow_colors(n):
    cmap = plt.cm.rainbow  # you can also try plt.cm.hsv
    return [cmap(i / n) for i in range(n)]

# --------------------------------------------------------------------------------
# Time stamp for file name
# --------------------------------------------------------------------------------
timestr = time.strftime("%Y%m%d-%H%M%S")

preds=[]
mtss=[]
purs=[]
delta2ss=[]

# --------------------------------------------------------------------------------
# We perform many simulations for different values of n, which is the number of
# copies of the input of each simulation (see the paper cited in the header).
# --------------------------------------------------------------------------------
ns = [2,4,8,16,32,64,128,256]
print("Parameters: T = ", T, ", dt = ", dt, ", i_mode = ", s_c_mode, ", x_0 = ", x_0, ", M = ", M, ", dps (digit precision) = ", ctx.dps, ", ns = ", ns, flush=True)

for n in ns:
    # --------------------------------------------------------------------------------
    # Initialization of useful quantities for the simulation with n copies.
    # --------------------------------------------------------------------------------
    mult = arb_mat(n+1,1)
    mult_n_minus_one = arb_mat(n+1,1)
    solutions1 = [x_0]
    pred = [x_0]                  # prediction
    discrete_sol = [x_0]          # solution of the ODE without normalization i.e. dx/dt = -x^3 + 0.5*x^5
    analytical_target_1 = [x_0]   # EXPERIMENTAL variation to calculate x
    analytical_target_2 = [x_0]   # EXPERIMENTAL variation to calculate x
    norm_pred = [x_0]             # EXPERIMENTAL variation to calculate x
    purities = [1.]               # purity of the reduced density matrix
    mts = [0.]                    # measured time (independent variable)
    c1s = [0]                     # first solution of second degree equation to normalize the state
    c2s = [0]                     # second solution of second degree equation to normalize the state
    eigenvalue_max = [1.]         # maximum eigenvalue of the reduced density matrix.
    delta2s=[0]
    
    print(f"Simulation with n = {n:5d} begins.", flush=True)
    
    def gamma(x):
        return (arb(1) - x*x).sqrt()
    
    # --------------------------------------------------------------------------------
    # We define a vector with components (b, a*x, gamma).
    # The second component contains the variable x with a constant of normalization a.
    # The first component is necessary to be able to represent non-homogeneous ODEs,
    # even though dx/dt = -x^3 is homogeneous in the RHS,
    # as suggested by equation (S2b) of the Supplementary material.
    # The third component is needed to normalize the state, as suggested in the
    # Supplementary material.
    # --------------------------------------------------------------------------------
    def phi(x):
        phi = arb_mat(2,1)
        phi = [x, gamma(x)]
        return phi
    phi_0 = phi(x_0)
    
    # --------------------------------------------------------------------------------
    # Print function for matrix.
    # --------------------------------------------------------------------------------
    def vector_print(s, m):
        return
        print(s, " :=")
        print(m.str(FLOAT_PREC, radius=True))
        return
    
    # --------------------------------------------------------------------------------
    # Initialization of max eigenvector of reduced density matrix (used below).
    # --------------------------------------------------------------------------------
    eigenvector_max_0 = [phi_0[0]]
    eigenvector_max_1 = [phi_0[1]]
    
    # --------------------------------------------------------------------------------
    # Define the scalar product between two quantum states in second quantization
    # notation (in which they are matrices)
    # The multiplicity vector must correspond to the dimension of the two quantum
    # states (n or n-1).
    # --------------------------------------------------------------------------------
    def vector_dot(v1, v2, mult):
        res = arb(0)
        for i in range(n+1):
            res += (mult[i,0]) * (v1[i,0]) * (v2[i,0])
        return res
    
    # --------------------------------------------------------------------------------
    # Coefficients of the two components of the hamiltonian
    # --------------------------------------------------------------------------------
    A_value = RESCALING_RATIO * arb(-1.)/(arb(2)*arb(n-1))
    B_value = arb(1.)
    
    # --------------------------------------------------------------------------------
    # Define the second quantized version of psi (the intial state), psi_a and psi_b
    # (useful for calculating the evolution of psi), multiplicity vectors,
    # hamiltonians.
    # --------------------------------------------------------------------------------
    psi = arb_mat(n+1,1)
    psi_0 = psi
    psi_a = arb_mat(n+1,1)
    psi_b = arb_mat(n+1,1)

    mult = arb_mat(n+1,1)
    mult_n_minus_one = arb_mat(n+1,1)

    ham_a = arb_mat(n+1,1)
    ham_b = arb_mat(n+1,1)

    for i in range(n+1):
        if i <= n:
            # --------------------------------------------------------------------------------
            # The index i is the multiplicity of x, thus n-i is the multiplicity of sqrt(1-x^2).
            # --------------------------------------------------------------------------------
            psi[i,0] = arb(x_0)**i * arb((1. - x_0*x_0)).sqrt()**(n-i)
            
            if PRINT:
                print("mode 3:", psi[i,0].str(FLOAT_PREC, radius=True))

            mult[i,0] = arb(math.factorial(n)) / (arb(math.factorial(i)) * arb(math.factorial(n - i)))
            
            ham_a[i,0] = arb(A_value) * arb(i-1)*arb(i)
            ham_b[i,0] = arb(B_value) * arb(n-i-1)*arb(n-i)
        if i <= n-1:
            mult_n_minus_one[i,0] = arb(math.factorial(n-1)) / arb((math.factorial(i)) * arb(math.factorial(n - 1 - i)))
    
    vector_print("psi", psi)
    vector_print("mult", mult)
    vector_print("ham_a", ham_a)
    vector_print("ham_b", ham_b)
    vector_print("mult_n_minus_one", mult_n_minus_one)
    
    # --------------------------------------------------------------------------------
    # Initializing useful variables.
    # --------------------------------------------------------------------------------
    x_2 = x_0
    x_3 = x_0
    x_4 = x_0
    x_at = x_0
    c_at = 1/np.sqrt(2)

    delta2 = arb(0)
    for nt in range(nT):
        mt = (nt + 1) * dt
        mts.append(mt)
        if PRINT:
            print("CRPT nt = ", nt, "n = ", n, "Range nt =", range(nT))

        # --------------------------------------------------------------------------------
        # psi update due to the hamiltonian without normalization (ham_a)
        # psi_a = psi * (1 + ham_a * dt)
        # where the products are elementwise
        # --------------------------------------------------------------------------------
        for i in range(n+1):
            psi_a[i,0] = psi[i,0] * (1 + ham_a[i,0] * dt)

        # --------------------------------------------------------------------------------
        # Correction of psi update due to the normalization part of the hamiltonian (ham_b)
        # as required in the supplementary material.
        # psi_b = psi * (ham_b * dt)
        # where the products are elementwise
        # --------------------------------------------------------------------------------
        for i in range(n+1):
            psi_b[i,0] = psi[i,0] * (ham_b[i,0] * dt)

        # --------------------------------------------------------------------------------
        # To normalize psi, the paper adds the third component of the vector phi.
        # we ask the norm of psi_a + psi_b*c_calculated to be equal to 1
        # Thus we need to solve a second degree equation for c_calculated:
        # --------------------------------------------------------------------------------
        a_eq = vector_dot(psi_b, psi_b, mult)
        b_eq = arb(2) * vector_dot(psi_a, psi_b, mult)
        c_eq = vector_dot(psi_a, psi_a, mult) - arb(1.)
        if PRINT:
            print("a_eq = ", a_eq.str(FLOAT_PREC, radius=True))
            print("b_eq = ", b_eq.str(FLOAT_PREC, radius=True))
            print("c_eq = ", c_eq.str(FLOAT_PREC, radius=True))
        delta_eq = b_eq**2 - 4*a_eq*c_eq
        if PRINT:
            print("delta_eq = ", delta_eq.str(FLOAT_PREC, radius=True))

        # --------------------------------------------------------------------------------
        # If the second degree equation is not solvable, we are not in the right regime.
        # Thus we end the simulation for this number n of copies.
        # -------------------------------------------------------------------------------- 
        if delta_eq < 0:
            if PRINT:
                print("CRPT delta_eq < 0", flush=True)
            break

        # --------------------------------------------------------------------------------
        # The second degree equation has two solutions. 
        # We choose the solution with the smallest absolute value.
        # We can also choose to print the two solutions and the chosen one.
        # --------------------------------------------------------------------------------
        c_calculated1 = -b_eq/(2*a_eq) + delta_eq.sqrt()/(2*a_eq)
        c_calculated2 = -b_eq/(2*a_eq) - delta_eq.sqrt()/(2*a_eq)
        c1s.append(c_calculated1)
        c2s.append(c_calculated2)
    
        if abs(c_calculated1) < abs(c_calculated2):
            c_calculated = c_calculated1
            if PRINT:
                print("> c_calculated1 = ", c_calculated1.str(FLOAT_PREC, radius=True))
                print("  c_calculated2 = ", c_calculated2.str(FLOAT_PREC, radius=True))
        else:
            c_calculated = c_calculated2
            if PRINT:
                print("  c_calculated1 = ", c_calculated1.str(FLOAT_PREC, radius=True))
                print("> c_calculated2 = ", c_calculated2.str(FLOAT_PREC, radius=True))

        if PRINT:
            print("type(A_value)", type(A_value))
 
        # --------------------------------------------------------------------------------
        # Calculations of other modes, as they are not costly.
        # --------------------------------------------------------------------------------
        c_analytical = -1 * A_value * x_2*x_2*x_2*x_2 / (1-x_2*x_2)**2
        c_analytical = c_analytical.real
        
        c_analytical_2 = -1 * A_value * (x_0**4)/((1-x_0**2+2*mt*x_0**2)**2)
        c_analytical_2 = c_analytical_2.real

        # --------------------------------------------------------------------------------
        # We decide whether to normalize with the analytical constant (C_ANALITICA),
        # whith the calculated constant that solves the second degree equation (C_CALCULATED)
        # or whether not to normalize (C_ZERO).
        # --------------------------------------------------------------------------------
        if c_mode == C_ANALYTICAL:
            psi = psi_a + (c_analytical * psi_b)
            
            delta2 += c_analytical
            if PRINT:
                print("delta2:", delta2.str(FLOAT_PREC, radius=True))
        elif c_mode == C_ANALYTICAL_SOL:
            psi = psi_a + (c_analytical_2 * psi_b)
            
            delta2 += c_analytical_2
            if PRINT:
                print("delta2:", delta2.str(FLOAT_PREC, radius=True))
        elif c_mode == C_CALCULATED:
            psi = psi_a + (c_calculated * psi_b)
            
            delta2 += c_calculated 
            if PRINT:
                print("delta2:", delta2.str(FLOAT_PREC, radius=True))
        elif c_mode == C_ZERO:
            s_c_mode = "C_ZERO"
            psi = psi_a
            
            delta2 += 0
            if PRINT:
                print("delta2:", delta2.str(FLOAT_PREC, radius=True))
        else:
            print("Error: c_mode assent")
            exit()

        # --------------------------------------------------------------------------------
        # Control prints.
        # --------------------------------------------------------------------------------
        if PRINT:
            vector_print("psi", psi)
        
        reduced_density_matrix = arb_mat(2, 2)
        
        # --------------------------------------------------------------------------------
        # We trace out n-1 copies and calculate the reduced density matrix
        # We use the fact that the matrix is symmetric to avoid double calculations.
        # --------------------------------------------------------------------------------
        for i in range(n):
            reduced_density_matrix[0,0] += mult_n_minus_one[i,0] * psi[i+1,0]   * psi[i+1,0]
            reduced_density_matrix[0,1] += mult_n_minus_one[i,0] * psi[i+1,0]   * psi[i,  0]
            reduced_density_matrix[1,1] += mult_n_minus_one[i,0] * psi[i,  0]   * psi[i,  0]
        reduced_density_matrix[1,0] = reduced_density_matrix[0,1]
    
        # --------------------------------------------------------------------------------
        # We calculate the purity of the reduced density matrix, which is expected to
        # remain near one in our regime.
        # Our calculation is indeed valid only in the regime where psi(t) is approximately
        # a composite state, as stated in equation (16) of the paper.
        # --------------------------------------------------------------------------------
        purity = (reduced_density_matrix * reduced_density_matrix).trace() / ((reduced_density_matrix.trace())**2)
        purities.append(purity)
        
        # --------------------------------------------------------------------------------
        # We calculate the eigenvalues and eigenvectors of the reduced density matrix.
        # The maximum eigenvalue will correspond to our new phi at time t, from which we
        # can find x(t).
        # The corresponding eigenvalue should be near 1 for the approximation to be valid:
        # this is the regime
        # in which the psi(t) state is a composite state, as required by equation (16).
        # --------------------------------------------------------------------------------
        eigenvalues, eigenvectors, _ = reduced_density_matrix.eig(left=True, right=True)

        index_of_max_eigenvalue = max(range(2), key=lambda k: abs(eigenvalues[k]))
        new_phi_component0 = eigenvectors[index_of_max_eigenvalue, 0]
        new_phi_component1 = eigenvectors[index_of_max_eigenvalue, 1]

        # --------------------------------------------------------------------------------
        # Print eigenvectors and eigenvalues
        # --------------------------------------------------------------------------------
        if PRINT:
            print("eigenvalues = ")
            for eigenv in eigenvalues:
                print(eigenv.str(FLOAT_PREC, radius=False), sep = " ", end="")
                print()
            print("eigenvectors = ")
            print(eigenvectors.str(FLOAT_PREC, radius=False))

        # --------------------------------------------------------------------------------
        # The eigenvector must be chosen with the convention that the 0-th component is
        # positive.
        # --------------------------------------------------------------------------------
        change_sign = new_phi_component0.sgn()
        new_phi_component0 = new_phi_component0 * change_sign
        new_phi_component1 = new_phi_component1 * change_sign
        
        eigenvector_max_0.append(new_phi_component0)
        eigenvector_max_1.append(new_phi_component1)
    
        # --------------------------------------------------------------------------------
        # Print the eigenvalue with maximum absolute value
        # --------------------------------------------------------------------------------
        max_eigenvalue = eigenvalues[index_of_max_eigenvalue]
        eigenvalue_max.append(max_eigenvalue)
    
        # --------------------------------------------------------------------------------
        # Calculations of pred (predictions) and discrete_sol (the analytical discrete
        # solution)
        # --------------------------------------------------------------------------------
        x_2_old = x_2
        x_2 = new_phi_component0
        pred.append(x_2)
        x_3 = x_3 - dt * (x_3**3 - 0.5*x_3**5) 
        discrete_sol.append(x_3)

        # --------------------------------------------------------------------------------
        # I calculate the analytical target function
        # --------------------------------------------------------------------------------
        x_at = x_at + dt*2*(n-1)*A_value * c_at**2 * x_at**3 * (1 - x_at**2)
        c_at = c_at + dt*2*(n-1)*A_value * c_at**3 * x_at**4 * (1 - c_at**2)
        analytical_target_1.append(x_at)
        analytical_target_2.append(c_at * x_at / np.sqrt(1 - c_at**2))
        delta2s.append((n - 1) * delta2 * dt)

    delta2ss.append(delta2s)
    preds.append(pred)
    mtss.append(mts)
    purs.append(purities)
    partial_end_time = time.time()
    duration = partial_end_time - partial_start_time
    partial_start_time = partial_end_time
    if PRINT:
        print(f"CRPT n = {n:5d} duration {duration:.4f} seconds", flush=True)
        print("delta2ss", delta2ss)

end_time = partial_end_time
duration = end_time - start_time
if PRINT:
    print(f"CRPT end nloop duration {duration:.4f} seconds", flush=True)

# --------------------------------------------------------------------------------
# Plot the solutions
# --------------------------------------------------------------------------------
t = np.linspace(0, T, nT+1)
dense_t = np.linspace(0, T, (nT+1)*10000)

solutions_analytic = 1/np.sqrt(2*dense_t*RESCALING_RATIO+1/(x_0**2))

plt.figure()

colors = rainbow_colors(len(mtss))

preds_t_s = []
for index in range (len(mtss)):
    preds_f = [float(x.real) for x in preds[index]]
    preds_t_s.append(preds_f)
    label = "n= " + str(ns[index])
    if PRINT:
            print("len(preds_f)", len(preds_f), " len(mtss[index])", len(mtss[index]))
    min_i = min(len(preds_f), len(mtss[index]))

    plt.plot(mtss[index][:min_i], preds_f[:min_i], label = label, marker = ',', color=colors[index])
if (len(t) != len(discrete_sol)):
    min_v = min(len(t), len(discrete_sol))
    print(f"len(t) {len(t)}  len(discrete_sol) {len(discrete_sol)} min_v {min_v}")
    plt.plot(t[:min_v], discrete_sol[:min_v], label = "d/dt x = -x^3 + x^5 / 2, discrete solution", marker=',', color='black')
else:
    plt.plot(t, discrete_sol, label = "d/dt x = -x^3 + x^5 / 2, discrete solution", marker=',', color='black')
plt.plot(dense_t, solutions_analytic, label = "d/dt (x) = -x^3, analytic solution", linestyle="--", marker = ',', color='black')


# --------------------------------------------------------------------------------
# Add labels, title, legend
# --------------------------------------------------------------------------------
plt.xlabel("t")
plt.ylabel("x")
plt.title("Solution of dx/dt = -x^3 for: x_0 = " + str(x_0) + ",\n n of copies = " + str(n) + ", M = " + str(M))
plt.legend()

# --------------------------------------------------------------------------------
# Generate image
# --------------------------------------------------------------------------------
filename = "img_solution_" + s_c_mode + "_" + timestr + ".png"
plt.savefig(filename, dpi=900)
if SHOW_IMG:
    plt.show()

# --------------------------------------------------------------------------------
# Save image
# --------------------------------------------------------------------------------
delta2ss_t_s = []
for index in range (len(mtss)):
    delta2ss_f = [float(x.real) for x in delta2ss[index]]
    delta2ss_t_s.append(delta2ss_f)
    if PRINT:
        print("len(delta2ss_f)", len(delta2ss_f), " len(mtss[index])", len(mtss[index]))
    min_i = min(len(delta2ss_f), len(mtss[index]))

if PRINT:
    print("delta2ss_t_s", delta2ss_t_s)
filename = "data_preds_mtss_ns_" + s_c_mode + "_" + timestr + ".plk"
with open(filename, "wb") as f:
    pickle.dump({"preds": preds_t_s, "mtss": mtss, "ns": ns, "T": T, "dt": dt, "dps": ctx.dps, "c_calculated_integss_t_s": delta2ss_t_s}, f)
plt.close('all')

# --------------------------------------------------------------------------------
# We want to create a second plot with norm, purity, c_calculated1, c_calculated2,
# c_analytical, the three values of eigenvector of max eigenvalue.
# The values are already calculated. now we will plot them.
# --------------------------------------------------------------------------------
plt.figure()

# --------------------------------------------------------------------------------
# Plot purities, c1s, c2s, eigenvector_max_0, eigenvector_max_1, eigenvector_max_2
# in the y axis while t is in the x axis
# --------------------------------------------------------------------------------
for index in range (len(mtss)):
    label = "purity " + str(ns[index])
    min_v = min(len(mtss[index]), len(purs[index]))
    plt.plot(mtss[index][:min_v], purs[index][:min_v], label = label, marker = ',')

# --------------------------------------------------------------------------------
# Add labels, title, legend
# --------------------------------------------------------------------------------
plt.xlabel("t")
plt.ylabel("values")
plt.title("Purity of solution of dx/dt = -x^3 for: x_0 = " + str(x_0) + ", n of copies = " + str(n) + ", M = " + str(M))
plt.legend()

filename = "img_purity___" + s_c_mode + "_" + timestr + ".png"
plt.savefig(filename, dpi=900)
if SHOW_IMG:
    plt.show()
plt.close('all')

# --------------------------------------------------------------------------------
# Calculation of the time of execution
# --------------------------------------------------------------------------------
end_time = time.time()
duration = end_time - start_time
if PRINT:
    print(f"CRPT Tot Duration: {duration:.4f} seconds", flush=True)

