"""
independent_sanity_check.py

Author: Yinglong Wu
Institution: Ludwig-Maximilians-Universitat Munchen (LMU)
Context: Master's Thesis - Post-Defense Sanity Check

Description:
This independent script provides a point-wise out-of-sample evaluation of the trained 
Differential Machine Learning (DML) surrogate for Arithmetic Asian Options. 
It evaluates the hedging sensitivities under a canonical Black-Scholes benchmark 
setting (S_t=100, r=0) across various states of moneyness.

The script explicitly compares:
1. True Delta: Evaluated via high-precision Monte Carlo Pathwise Derivatives.
2. Neural Delta: Extracted natively via algorithmic differentiation from the trained surrogate.
"""

import os
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader

# Securely import established modules without modifying the original codebase
from advanced_asian_engine.config import SEED, DEVICE, Params
from advanced_asian_engine.data_generation import AsianDataGenerator
from advanced_asian_engine.models import AsianANN
from advanced_asian_engine.train import train_dml_model

def execute_sanity_check():
    print("=" * 85)
    print("PHASE 1: RECONSTRUCTING NEURAL MANIFOLD & DOMAIN MAPPING")
    print("=" * 85)
    
    # 1. Regenerate data to accurately extract the identical standardization mappings
    generator = AsianDataGenerator()
    S_K, A_K, tau, r, sigma, V_K, delta_true = generator.generate_data()
    
    X = np.column_stack([S_K, A_K, tau, r, sigma])
    y_combined = np.column_stack([V_K, delta_true])
    
    X_temp, _, y_temp, _ = train_test_split(X, y_combined, test_size=0.1, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=1/9, random_state=SEED)
    
    # Extract generalized chain rule domain mapping factors
    scaler_X = StandardScaler().fit(X_train)
    scaler_y_price = StandardScaler().fit(y_train[:, 0].reshape(-1, 1))
    
    domain_scale_factor = float(scaler_X.scale_[0] / scaler_y_price.scale_[0])
    physical_delta_scale = float(scaler_y_price.scale_[0] / scaler_X.scale_[0])
    
    X_train_t = torch.tensor(scaler_X.transform(X_train), dtype=torch.float32)
    y_train_t = torch.tensor(np.column_stack([
        scaler_y_price.transform(y_train[:, 0].reshape(-1, 1)).flatten(), 
        y_train[:, 1] * domain_scale_factor
    ]), dtype=torch.float32)
    
    X_val_t = torch.tensor(scaler_X.transform(X_val), dtype=torch.float32)
    y_val_t = torch.tensor(np.column_stack([
        scaler_y_price.transform(y_val[:, 0].reshape(-1, 1)).flatten(), 
        y_val[:, 1] * domain_scale_factor
    ]), dtype=torch.float32)
    
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=Params.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=Params.BATCH_SIZE, shuffle=False)
    
    # 2. Re-instantiate the C^\infty Softplus architecture and optimize
    model = AsianANN().to(DEVICE)
    train_dml_model(model, train_loader, val_loader)
    
    print("\n" + "=" * 85)
    print("PHASE 2: POINT-WISE EVALUATION (BENCHMARK: S_t=100, r=0)")
    print("=" * 85)
    
    # Scenarios spanning different times to maturity (tau), volatilities, and moneyness
    # Note: T_total is fixed at 1.0 based on the thesis framework.
    scenarios = [
        (1.0, 0.1, 90,  "ITM"),
        (1.0, 0.1, 100, "ATM"),
        (1.0, 0.1, 110, "OTM"),
        (0.5, 0.2, 90,  "ITM"),
        (0.5, 0.2, 100, "ATM"),
        (0.5, 0.2, 110, "OTM")
    ]
    
    n_paths = 200000 
    n_steps = 100
    S_t = 100.0
    A_t = 100.0  # Assuming running average tracks spot cleanly for this benchmark
    r_test = 0.0
    
    print(f"{'Time To Mat(tau)':<18} | {'Vol(sigma)':<10} | {'Strike(K)':<10} | {'Moneyness':<10} | {'True Delta':<12} | {'Neural Delta':<12} | {'Abs. Diff'}")
    print("-" * 105)
    
    model.eval()
    for tau, sigma, K, state in scenarios:
        # A. Ground Truth Computation: Pathwise Derivative via Monte Carlo
        np.random.seed(42)
        dt = tau / n_steps
        
        Z_half = np.random.standard_normal((n_paths // 2, n_steps))
        Z = np.concatenate([Z_half, -Z_half], axis=0) # Antithetic Variates
        
        drift = (r_test - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt) * Z
        log_paths = np.log(S_t) + np.cumsum(drift + diffusion, axis=1)
        S_paths = np.exp(log_paths)
        
        # Vectorized Trapezoidal Integration
        trapz_integral = dt * (0.5 * S_t + np.sum(S_paths[:, :-1], axis=1) + 0.5 * S_paths[:, -1])
        t_elapsed = 1.0 - tau
        A_T = (t_elapsed * A_t + trapz_integral) / 1.0
        
        indicator = (A_T > K).astype(np.float64)
        dA_T_dS_t = trapz_integral / (1.0 * S_t)
        true_delta = np.mean(indicator * dA_T_dS_t) * np.exp(-r_test * tau)
        
        # B. DML Inference: Exact spatial gradients via Algorithmic Differentiation
        x_t = S_t / K
        a_t = A_t / K  
        X_input = np.array([[x_t, a_t, tau, r_test, sigma]])
        
        X_scaled = torch.tensor(scaler_X.transform(X_input), dtype=torch.float32).to(DEVICE)
        X_scaled.requires_grad_(True)
        
        pred_scaled = model(X_scaled)
        
        # Exact Reverse-Mode AD
        grad = torch.autograd.grad(
            outputs=pred_scaled, inputs=X_scaled, 
            grad_outputs=torch.ones_like(pred_scaled), 
            create_graph=False
        )[0]
        
        # Inverse Generalized Chain Rule mapping
        nn_delta = float((grad[:, 0].detach().cpu().numpy()[0]) * physical_delta_scale)
        abs_diff = abs(true_delta - nn_delta)
        
        print(f"{tau:<18.1f} | {sigma:<10.1f} | {K:<10d} | {state:<10} | {true_delta:<12.5f} | {nn_delta:<12.5f} | {abs_diff:<12.5e}")
        
    print("=" * 105)
    print("\n[SUCCESS] Sanity check completed safely in sandboxed environment.")

if __name__ == "__main__":
    execute_sanity_check()