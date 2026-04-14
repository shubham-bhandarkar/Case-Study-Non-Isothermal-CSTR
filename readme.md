# 🔬 Nonlinear Dynamics & Bifurcation Analysis of a Non-Isothermal CSTR

##  Overview
  

The objective is to **analyze system dynamics using numerical methods** and build intuition for **nonlinear systems**, which are widely applicable in engineering.


##  Mathematical Model

We model a non-isothermal CSTR with an **exothermic reaction**:

### Dimensionless Governing Equations


##  Methods Used

### 🔹 1. Nonlinear Solver
- Newton–Raphson method  
- Solves steady-state nonlinear equations  

### 🔹 2. Continuation Method
- Tracks steady-state solutions as parameter (`τ`) varies  
- Identifies bifurcation points  

### 🔹 3. Stability Analysis
- Jacobian matrix evaluation  
- Eigenvalue analysis  
- Classification of stable vs unstable equilibria  

### 🔹 4. Visualization
- Bifurcation diagrams  
- Regime transitions  
- Turning points (ignition/extinction)

---

## 📊 Key Results

- **Multiple steady states** exist for the same operating conditions  
- System exhibits **hysteresis behavior**  
- Identified:
  - Lower turning point (ignition)
  - Upper turning point (extinction)  
- Region of **bistability** where system can operate in two distinct states  

---

## Output

The bifurcation diagram shows:

- Stable branches → solid lines  
- Unstable branch → dashed line  
- Turning points → ignition/extinction  

> The system transitions sharply between low and high temperature states depending on operating conditions.

---
