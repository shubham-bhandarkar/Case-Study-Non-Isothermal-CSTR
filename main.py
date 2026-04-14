import numpy as np
import matplotlib.pyplot as plt



def TauToD(tau):
    # Convert residence time tau to Damköhler number Da
    return 2.6e20 * tau

def getR(x, b, g, D):
    
    # Compute residuals for the steady-state equations
    
    x1, x2 = x
    exp_term = np.exp(-b / x2)
    # Return as column vector (2x1) to match MATLAB
    return np.array([
        [1 - x1 - D * x1 * exp_term],
        [1 - x2 + D * g * x1 * exp_term]
    ])

def getJ(x, b, g, D): #Compute Jacobian matrix
    
    x1, x2 = x
    exp_term = np.exp(-b / x2)
    
    
    J = np.array([
        [-1 - D * exp_term, 
         -D * x1 * exp_term * b / (x2**2)], 
        [D * g * exp_term, 
         -1 + D * g * x1 * exp_term * b / (x2**2)] 
    return J

def nonlinear_newton_raphson(x, tol, b, g, D, kmax=20): #Newton-Raphson solver
    
    k = 0
    x = np.array(x, dtype=float)
    
    R = getR(x, b, g, D)
    
    while np.linalg.norm(R) > tol and k < kmax:
        J = getJ(x, b, g, D)
        
        
        try:
            del_x = np.linalg.solve(J, -R.flatten())
        except np.linalg.LinAlgError:
            return x, 0
        
        x = x + del_x
        k += 1
        R = getR(x, b, g, D)
    
    
    if k >= kmax or np.any(np.isinf(x)) or np.any(np.isnan(x)):
        return x, 0
    else:
        return x, 1

def check_stability(J): # Check stability by analyzing eigenvalues
    
    a, b = J[0, 0], J[0, 1]
    c, d = J[1, 0], J[1, 1]
    
    trace = a + d
    det = a * d - b * c
    discr = trace**2 - 4 * det
    
    if discr < 0:
        # Complex eigenvalues - check real part (trace/2)
        if trace > 0:
            return 0  # Unstable
        else:
            return 1  # Stable
    else:
        # Real eigenvalues - check the larger one
        lambda_max = (trace + np.sqrt(discr)) / 2
        if lambda_max > 0:
            return 0
        else:
            return 1

def continuation_tau(x, tau, g, b, dtau): # Zero-order continuation
    
    stop = 1  
    count = 0
    tau_out = []
    x2_out = []
    
    x_current = np.array(x, dtype=float)
    tau_current = tau
    
    while stop > 0:
        D = TauToD(tau_current)
        tol = 1e-8
        x_current, flag = nonlinear_newton_raphson(x_current, tol, b, g, D)
        
        if flag == 0:
            stop = -1  # Stop the loop
        else:
            x2_out.append(x_current[1])
            tau_out.append(tau_current)
            tau_current += dtau  # Update tau for NEXT iteration
            count += 1
    
    return np.array(tau_out), np.array(x2_out)

def continuation_tau_stab(x, tau, g, b, dtau):
    
    # Continuation with stability 
    
    stop = 1
    tau_out = []
    x2_out = []
    stable = []
    
    x_current = np.array(x, dtype=float)
    tau_current = tau
    
    while stop > 0:
        D = TauToD(tau_current)
        tol = 1e-8
        x_current, flag = nonlinear_newton_raphson(x_current, tol, b, g, D)
        
        if flag == 0:
            stop = -1
        else:
            J = getJ(x_current, b, g, D)
            stable.append(check_stability(J))
            x2_out.append(x_current[1])
            tau_out.append(tau_current)
            tau_current += dtau
    
    return np.array(tau_out), np.array(x2_out), np.array(stable)



if __name__ == "__main__":
    
    gamma = 0.1333
    beta = 50.327
    
    print("=" * 70)
    print("NON-ISOTHERMAL CSTR BIFURCATION ANALYSIS")
    print("=" * 70)
    print(f"γ (Prater number) = {gamma}")
    print(f"β (dimensionless activation energy) = {beta}")
    print()
    

    print("Step 1: Tracing LOWER branch (cold steady states)...")
    tau_start = 0.1
    dtau = 0.005
    x_initial = np.array([0.9, 1.0])  # Low conversion, feed temperature
    
    tau_lower, x2_lower = continuation_tau(x_initial, tau_start, gamma, beta, dtau)
    print(f"  → Found {len(tau_lower)} points")
    print(f"  → Stopped at τ = {tau_lower[-1]:.4f} (turning point)")
    print()
    

    print("Step 2: Tracing UPPER branch (hot steady states)...")
    tau_start = 2.0
    dtau = -0.005
    x_initial = np.array([0.04, 1.14])  # High conversion, elevated temperature
    
    tau_upper, x2_upper = continuation_tau(x_initial, tau_start, gamma, beta, dtau)
    print(f"  → Found {len(tau_upper)} points")
    print(f"  → Stopped at τ = {tau_upper[-1]:.4f} (turning point)")
    print()
    

    print("Step 3: Finding MIDDLE branch seed point...")
    tau_mid = 1.0
    D_mid = TauToD(tau_mid)
    x_mid_guess = np.array([0.4, 1.08])
    
    x_mid, flag = nonlinear_newton_raphson(x_mid_guess, 1e-8, beta, gamma, D_mid)
    
    if flag == 1:
        print(f"  → Converged to: x1 = {x_mid[0]:.6f}, x2 = {x_mid[1]:.6f}")
        
        # March UP from middle
        tau_up, x2_up = continuation_tau(x_mid, tau_mid, gamma, beta, 0.005)
        print(f"  → Marching up: {len(tau_up)} points (to τ = {tau_up[-1]:.4f})")
        
        # March DOWN from middle
        tau_down, x2_down = continuation_tau(x_mid, tau_mid, gamma, beta, -0.005)
        print(f"  → Marching down: {len(tau_down)} points (to τ = {tau_down[-1]:.4f})")
        
        # Combine (reverse down branch so it's increasing)
        tau_middle = np.concatenate([tau_down[::-1], tau_up[1:]])
        x2_middle = np.concatenate([x2_down[::-1], x2_up[1:]])
    else:
        print("  ✗ FAILED to converge!")
        tau_middle = np.array([])
        x2_middle = np.array([])
    print()
    

    print("Step 4: Analyzing stability...")
    
    # Lower branch with stability
    tau_start = 0.1
    x_initial = np.array([0.9, 1.0])
    tau_lower_stab, x2_lower_stab, stable_lower = continuation_tau_stab(
        x_initial, tau_start, gamma, beta, 0.005
    )
    
    # Upper branch with stability
    tau_start = 2.0
    x_initial = np.array([0.04, 1.14])
    tau_upper_stab, x2_upper_stab, stable_upper = continuation_tau_stab(
        x_initial, tau_start, gamma, beta, -0.005
    )
    
    n_stable_lower = np.sum(np.array(stable_lower) == 1)
    n_stable_upper = np.sum(np.array(stable_upper) == 1)
    print(f"  → Lower branch: {n_stable_lower} stable, {len(stable_lower)-n_stable_lower} unstable")
    print(f"  → Upper branch: {n_stable_upper} stable, {len(stable_upper)-n_stable_upper} unstable")
    print()
    

    print("Step 5: Generating bifurcation diagram...")
    
    plt.figure(figsize=(12, 8))
    
    # Plot lower branch (stable = solid, unstable = dashed)
    stable_lower_bool = np.array(stable_lower) == 1
    plt.plot(tau_lower_stab[stable_lower_bool], x2_lower_stab[stable_lower_bool], 
             'b-', linewidth=2.5, label='Stable')
    plt.plot(tau_lower_stab[~stable_lower_bool], x2_lower_stab[~stable_lower_bool], 
             'r--', linewidth=2.5, label='Unstable')
    
    # Plot upper branch
    stable_upper_bool = np.array(stable_upper) == 1
    plt.plot(tau_upper_stab[stable_upper_bool], x2_upper_stab[stable_upper_bool], 
             'b-', linewidth=2.5)
    plt.plot(tau_upper_stab[~stable_upper_bool], x2_upper_stab[~stable_upper_bool], 
             'r--', linewidth=2.5)
    
    # Plot middle branch if available
    if len(tau_middle) > 0:
        plt.plot(tau_middle, x2_middle, 'r--', linewidth=2.5)
    
    # Formatting
    plt.xlabel(r'Residence time $\tau = V/q$', fontsize=14)
    plt.ylabel(r'Dimensionless temperature $x_2 = T/T_F$', fontsize=14)
    plt.title('Non-isothermal CSTR: Bifurcation Diagram', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlim(0, 2.1)
    plt.ylim(0.99, 1.16)
    
    # Mark turning points
    if len(tau_lower) > 0:
        plt.plot(tau_lower[-1], x2_lower[-1], 'ko', markersize=8, markeredgewidth=2)
        plt.annotate(f'LP₁: τ={tau_lower[-1]:.3f}', 
                    xy=(tau_lower[-1], x2_lower[-1]),
                    xytext=(tau_lower[-1]+0.15, x2_lower[-1]-0.008),
                    fontsize=10, ha='left')
    
    if len(tau_upper) > 0:
        plt.plot(tau_upper[-1], x2_upper[-1], 'ko', markersize=8, markeredgewidth=2)
        plt.annotate(f'LP₂: τ={tau_upper[-1]:.3f}', 
                    xy=(tau_upper[-1], x2_upper[-1]),
                    xytext=(tau_upper[-1]-0.35, x2_upper[-1]+0.005),
                    fontsize=10, ha='left')
    
    plt.tight_layout()
    plt.savefig('cstr_bifurcation.png', dpi=150, bbox_inches='tight')
    plt.show()
    

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Lower turning point (ignition): τ = {tau_lower[-1]:.4f}, x₂ = {x2_lower[-1]:.5f}")
    print(f"Upper turning point (extinction): τ = {tau_upper[-1]:.4f}, x₂ = {x2_upper[-1]:.5f}")
    print()
    print(f"Bistability region: {tau_upper[-1]:.4f} < τ < {tau_lower[-1]:.4f}")
    print()
    print("Key observations:")
    print("  • For τ < lower turning point: Single cold steady state")
    print("  • For τ > upper turning point: Single hot steady state")
    print("  • Between turning points: Three steady states (two stable, one unstable)")
    print()
    print("This is a HYSTERESIS BIFURCATION (also called Saddle-Node bifurcation)")
    
    # Show the three steady states at τ = 1.0
    if flag == 1:
        print("\n" + "-" * 70)
        print("Three steady states at τ = 1.0:")
        print("-" * 70)
        
        # Find cold steady state
        idx = np.argmin(np.abs(tau_lower_stab - 1.0))
        print(f"  Cold (stable):   x₂ = {x2_lower_stab[idx]:.6f}")
        
        print(f"  Middle (unstable): x₁ = {x_mid[0]:.6f}, x₂ = {x_mid[1]:.6f}")
        
        # Find hot steady state
        idx = np.argmin(np.abs(tau_upper_stab - 1.0))
        print(f"  Hot (stable):    x₂ = {x2_upper_stab[idx]:.6f}")