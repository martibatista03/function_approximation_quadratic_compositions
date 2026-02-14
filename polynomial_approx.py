import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

def evaluate_chain(params, x):
    k_layers = len(params) // 3
    current_val = x
    for i in range(k_layers):
        # Indexing to evaluate q1(q2(...qk(x)))
        idx = i * 3
        a, b, c = params[idx : idx + 3]
        current_val = a * current_val**2 + b * current_val + c
    return current_val

def solve_for_k(f, x_data, y_data, k, prev_params=None):
    def objective(params):
        pred = evaluate_chain(params, x_data)
        # Using Mean Squared Error + a tiny penalty for huge coefficients (regularization)
        return np.mean((y_data - pred)**2) + 1e-7 * np.sum(params**2)

    if prev_params is None:
        # Initial guess for k=1: A simple quadratic fit
        guess = np.polyfit(x_data, y_data, 2)
    else:
        # WARM START: Take existing chain and add an "almost identity" layer
        # Adding tiny noise [1e-4] prevents the 'Zero Gradient' trap
        new_layer = np.array([0.0, 1.0, 0.0]) + np.random.normal(0, 1e-3, 3)
        guess = np.concatenate([prev_params, new_layer])
    
    # We use 'SLSQP' or 'BFGS' with more iterations for deeper chains
    res = minimize(objective, guess, method='L-BFGS-B', 
                   options={'ftol': 1e-12, 'maxiter': 5000})
    return res.x

def build_until_precision(f, domain, threshold, max_k=10):
    x_fine = np.linspace(domain[0], domain[1], 500)
    y_true = f(x_fine)
    
    best_params = None
    
    print(f"{'Layers (k)':<12} | {'Degree (2^k)':<15} | {'Max Error':<15}")
    print("-" * 45)

    for k in range(1, max_k + 1):
        # We try a few restarts for each k to avoid local minima
        best_err_for_k = float('inf')
        best_params_for_k = None
        
        for attempt in range(3): # 3 tries with different random noise
            params = solve_for_k(f, x_fine, y_true, k, best_params)
            y_pred = evaluate_chain(params, x_fine)
            err = np.max(np.abs(y_true - y_pred))
            
            if err < best_err_for_k:
                best_err_for_k = err
                best_params_for_k = params
        
        best_params = best_params_for_k
        print(f"{k:<12} | {2**k:<15} | {best_err_for_k:.10f}")
        
        if best_err_for_k < threshold:
            print(f"\nTarget reached at k={k} layers!")
            break
            
    return best_params, k

# --- Run ---
f_target = lambda x: 1 / (1 + np.exp(-x))
domain = [-3, 3]
target_precision = 1e-4 # Try a more modest threshold first

best_p, final_k = build_until_precision(f_target, domain, target_precision)

# --- Plot ---
x_plot = np.linspace(domain[0], domain[1], 1000)
plt.figure(figsize=(10, 4))
plt.plot(x_plot, f_target(x_plot), 'k--', label='True Sigmoid', alpha=0.5)
plt.plot(x_plot, evaluate_chain(best_p, x_plot), 'r', label='Decomposed Poly')
plt.title(f"Approximation with {final_k} layers (Degree {2**final_k})")
plt.legend()
plt.show()
