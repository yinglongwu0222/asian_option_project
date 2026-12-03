import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from torch.utils.data import TensorDataset, DataLoader

from advanced_asian_engine.config import SEED, DEVICE, Params, setup_plotting
from advanced_asian_engine.data_generation import AsianDataGenerator
from advanced_asian_engine.models import AsianANN
from advanced_asian_engine.train import train_dml_model

def evaluate_moneyness_stratified(S_K_test, true_price, preds_price, true_delta, pred_delta):
    print("\n" + "="*80)
    print("MONEYNESS-STRATIFIED PERFORMANCE ANALYSIS (For Thesis Table)")
    print("="*80)
    print(f"{'Category':<25} | {'Price MSE':<10} | {'Price MAE':<10} | {'Delta MSE':<10} | {'Delta MAE':<10}")
    print("-" * 80)
    
    otm_mask = S_K_test < 0.90
    atm_mask = (S_K_test >= 0.90) & (S_K_test <= 1.10)
    itm_mask = S_K_test > 1.10

    categories = [("OTM (S_t/K < 0.90)", otm_mask),
                  ("ATM (0.90 <= S_t/K <= 1.10)", atm_mask),
                  ("ITM (S_t/K > 1.10)", itm_mask)]

    for name, mask in categories:
        if np.sum(mask) > 0:
            mse_p = np.mean((preds_price[mask] - true_price[mask])**2)
            mae_p = np.mean(np.abs(preds_price[mask] - true_price[mask]))
            mse_d = np.mean((pred_delta[mask] - true_delta[mask])**2)
            mae_d = np.mean(np.abs(pred_delta[mask] - true_delta[mask]))
            print(f"{name:<25} | {mse_p:<10.2e} | {mae_p:<10.2e} | {mse_d:<10.2e} | {mae_d:<10.2e}")
    print("="*80)

def generate_thesis_visualizations(model, scaler_X, scaler_y_price, physical_delta_scale, true_price, preds_price, X_test):
    print("\nRendering high-fidelity LaTeX-grade visualizations for thesis...")
    setup_plotting()
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    S_K_test = X_test[:, 0] 
    errors = preds_price.flatten() - true_price.flatten()
    
    scatter = ax1.scatter(S_K_test, errors, c=np.abs(errors), cmap='coolwarm', alpha=0.3, s=5)
    ax1.axhline(0, color='black', linestyle='--', linewidth=1.5)
    ax1.axvline(1.0, color='gray', linestyle=':', linewidth=2, label='At-The-Money (ATM)')
    
    ax1.set_title(r'Out-of-Sample Pricing Error Topology vs. Spot Moneyness')
    ax1.set_xlabel(r'Spot Moneyness ($S_t/K$)')
    ax1.set_ylabel(r'Pricing Error ($V_{Predicted} - V_{True}$)')
    plt.colorbar(scatter, label='Absolute Error Magnitude')
    ax1.legend()
    fig1.savefig(os.path.join(script_dir, 'thesis_1_error_moneyness.pdf'), format='pdf', bbox_inches='tight')
    plt.close(fig1)

    fig2, (ax2_price, ax2_delta, ax2_gamma) = plt.subplots(1, 3, figsize=(22, 6))
    S_range = np.linspace(0.6, 1.4, 150)
    taus = [0.2, 0.5, 1.0]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    model.eval()
    for tau, col in zip(taus, colors):
        synth_X = np.column_stack([
            S_range, np.full_like(S_range, 1.0), np.full_like(S_range, tau),
            np.full_like(S_range, 0.05), np.full_like(S_range, 0.20)
        ])
        
        synth_X_scaled = torch.tensor(scaler_X.transform(synth_X), dtype=torch.float32).to(DEVICE)
        synth_X_scaled.requires_grad_(True)
        
        preds_scaled = model(synth_X_scaled)
        prices = scaler_y_price.inverse_transform(preds_scaled.detach().cpu().numpy()).flatten()
        
        grads = torch.autograd.grad(outputs=preds_scaled, inputs=synth_X_scaled, 
                                    grad_outputs=torch.ones_like(preds_scaled), 
                                    create_graph=True)[0]
        deltas = (grads[:, 0].detach().cpu().numpy().flatten()) * physical_delta_scale
        
        physical_gamma_scale = float(scaler_y_price.scale_[0] / (scaler_X.scale_[0] ** 2))
        hessian = torch.autograd.grad(outputs=grads[:, 0], inputs=synth_X_scaled, 
                                      grad_outputs=torch.ones_like(grads[:, 0]), 
                                      create_graph=False)[0]
        gammas = (hessian[:, 0].detach().cpu().numpy().flatten()) * physical_gamma_scale

        ax2_price.plot(S_range, prices, label=rf'$\tau = {tau}$', color=col, linewidth=2.5)
        ax2_delta.plot(S_range, deltas, label=rf'$\tau = {tau}$', color=col, linewidth=2.5)
        ax2_gamma.plot(S_range, gammas, label=rf'$\tau = {tau}$', color=col, linewidth=2.5)

    ax2_price.set_title(r'Option Value ($V/K$)')
    ax2_price.set_xlabel(r'Spot Moneyness ($S_t/K$)')
    ax2_price.legend()
    
    ax2_delta.set_title(r'First-Order Sensitivity (Delta $\Delta$)')
    ax2_delta.set_xlabel(r'Spot Moneyness ($S_t/K$)')
    
    ax2_gamma.set_title(r'Second-Order Implied Convexity ($K \cdot \Gamma$)')
    ax2_gamma.set_xlabel(r'Spot Moneyness ($S_t/K$)')

    plt.suptitle(r'Cross-Sectional Neural Mechanics (Fixed $A_t/K=1.0$)', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig2.savefig(os.path.join(script_dir, 'thesis_2_cross_sections_gamma.pdf'), format='pdf', bbox_inches='tight')
    plt.close(fig2)

    fig3 = plt.figure(figsize=(24, 8))
    ax3_price = fig3.add_subplot(131, projection='3d')
    ax3_delta = fig3.add_subplot(132, projection='3d')
    ax3_gamma = fig3.add_subplot(133, projection='3d')

    S_mesh = np.linspace(0.6, 1.4, 50)
    A_mesh = np.linspace(0.6, 1.4, 50)
    S_grid, A_grid = np.meshgrid(S_mesh, A_mesh)
    
    synth_X_3d = np.column_stack([
        S_grid.flatten(), A_grid.flatten(),
        np.full_like(S_grid.flatten(), 0.5), 
        np.full_like(S_grid.flatten(), 0.05),
        np.full_like(S_grid.flatten(), 0.20)
    ])
    
    synth_X_3d_scaled = torch.tensor(scaler_X.transform(synth_X_3d), dtype=torch.float32).to(DEVICE)
    synth_X_3d_scaled.requires_grad_(True)
    
    preds_3d_scaled = model(synth_X_3d_scaled)
    prices_3d = scaler_y_price.inverse_transform(preds_3d_scaled.detach().cpu().numpy()).reshape(S_grid.shape)
    
    grads_3d = torch.autograd.grad(outputs=preds_3d_scaled, inputs=synth_X_3d_scaled, grad_outputs=torch.ones_like(preds_3d_scaled), create_graph=True)[0]
    deltas_3d = (grads_3d[:, 0].detach().cpu().numpy().reshape(S_grid.shape)) * physical_delta_scale

    hessian_3d = torch.autograd.grad(outputs=grads_3d[:, 0], inputs=synth_X_3d_scaled, grad_outputs=torch.ones_like(grads_3d[:, 0]), create_graph=False)[0]
    gammas_3d = (hessian_3d[:, 0].detach().cpu().numpy().reshape(S_grid.shape)) * physical_gamma_scale

    surf1 = ax3_price.plot_surface(S_grid, A_grid, prices_3d, cmap='viridis', edgecolor='none', alpha=0.9)
    ax3_price.set_title(r'Implied Neural Price Manifold ($V/K$)')
    ax3_price.set_xlabel(r'Spot Moneyness ($S_t/K$)')
    ax3_price.set_ylabel(r'Running Avg ($A_t/K$)')
    fig3.colorbar(surf1, ax=ax3_price, shrink=0.5, aspect=10)

    surf2 = ax3_delta.plot_surface(S_grid, A_grid, deltas_3d, cmap='plasma', edgecolor='none', alpha=0.9)
    ax3_delta.set_title(r'Implied Autograd Delta Manifold ($\Delta$)')
    ax3_delta.set_xlabel(r'Spot Moneyness ($S_t/K$)')
    ax3_delta.set_ylabel(r'Running Avg ($A_t/K$)')
    fig3.colorbar(surf2, ax=ax3_delta, shrink=0.5, aspect=10)
    
    surf3 = ax3_gamma.plot_surface(S_grid, A_grid, gammas_3d, cmap='magma', edgecolor='none', alpha=0.9)
    ax3_gamma.set_title(r'Implied Autograd Gamma Manifold ($K \cdot \Gamma$)')
    ax3_gamma.set_xlabel(r'Spot Moneyness ($S_t/K$)')
    ax3_gamma.set_ylabel(r'Running Avg ($A_t/K$)')
    fig3.colorbar(surf3, ax=ax3_gamma, shrink=0.5, aspect=10)

    fig3.savefig(os.path.join(script_dir, 'thesis_3_3d_surfaces.pdf'), format='pdf', bbox_inches='tight')
    plt.close(fig3)
    print(f"Publication-ready thesis visuals successfully saved to {script_dir}")

def plot_results(train_losses, val_losses, true_price, preds_price, r2_price, true_delta, pred_delta, mse_delta, r2_delta):
    setup_plotting()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax0, ax1, ax2, ax3 = axes.flatten()
    
    true_price, preds_price = true_price.flatten(), preds_price.flatten()
    true_delta, pred_delta = true_delta.flatten(), pred_delta.flatten()

    ax0.plot(train_losses, label='Train Joint Loss (DML)')
    ax0.plot(val_losses, label='Validation Joint Loss')
    ax0.set_yscale('log')
    ax0.set_title(r'DiffML Topographical Convergence')
    ax0.set_xlabel(r'Epochs')
    ax0.set_ylabel(r'Log Loss')
    ax0.legend()
    
    disp_pts = min(2500, len(true_price)) 
    ax1.scatter(true_price[:disp_pts], preds_price[:disp_pts], alpha=0.3, s=3, color='navy', label='Predictions')
    ax1.plot([true_price.min(), true_price.max()], [true_price.min(), true_price.max()], 'r--', label='Perfect Fit')
    ax1.set_title(r'Pricing: Neural Network vs Monte Carlo')
    ax1.set_xlabel(r'True Price (Normalized)')
    ax1.set_ylabel(r'Predicted Price (Normalized)')
    ax1.text(0.05, 0.95, rf"$R^2 = {r2_price:.6f}$", transform=ax1.transAxes, fontsize=12, bbox=dict(boxstyle='round', facecolor='white', alpha=0.9), zorder=5, verticalalignment='top')
    ax1.legend()

    errors = preds_price - true_price
    ax2.hist(errors, bins=100, edgecolor='none', alpha=0.7, color='steelblue')
    ax2.axvline(0, color='r', linestyle='dashed', linewidth=1.5, label='Zero Error')
    ax2.set_title(r'Out-of-Sample Pricing Error Distribution')
    ax2.set_xlabel(r'Error (Predicted - True)')
    ax2.set_ylabel(r'Frequency')
    ax2.legend()
    
    ax3.scatter(true_delta[:disp_pts], pred_delta[:disp_pts], alpha=0.3, s=3, color='forestgreen', label='Predictions')
    ax3.plot([true_delta.min(), true_delta.max()], [true_delta.min(), true_delta.max()], 'r--', label='Perfect Fit')
    ax3.set_title(r'Hedging Delta: Autograd vs Pathwise Derivative')
    ax3.set_xlabel(r'True Pathwise Delta')
    ax3.set_ylabel(r'Predicted Autograd Delta')
    ax3.text(0.05, 0.95, rf"MSE = {mse_delta:.2e}" + "\n" + rf"$R^2 = {r2_delta:.6f}$", transform=ax3.transAxes, fontsize=12, bbox=dict(boxstyle='round', facecolor='white', alpha=0.9), zorder=5, verticalalignment='top')
    ax3.legend()
    
    plt.suptitle(r'Arithmetic Asian Options: Deep Learning Framework Execution', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    fig.savefig(os.path.join(script_dir, 'asian_ml_diagnostics.pdf'), format='pdf', bbox_inches='tight')
    plt.close(fig)

def main():
    print("=" * 80)
    print("STAGE 2: ADVANCED DIFFERENTIAL DEEP LEARNING FOR ASIAN OPTIONS")
    print("=" * 80)
    
    generator = AsianDataGenerator()
    S_K, A_K, tau, r, sigma, V_K, delta_true = generator.generate_data()
    
    X = np.column_stack([S_K, A_K, tau, r, sigma])
    y_combined = np.column_stack([V_K, delta_true])

    X_temp, X_test, y_temp, y_test = train_test_split(X, y_combined, test_size=0.1, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=1/9, random_state=SEED)

    scaler_X = StandardScaler().fit(X_train)
    scaler_y_price = StandardScaler().fit(y_train[:, 0].reshape(-1, 1))

    domain_scale_factor = float(scaler_X.scale_[0] / scaler_y_price.scale_[0])
    physical_delta_scale = float(scaler_y_price.scale_[0] / scaler_X.scale_[0])

    X_train_t = torch.tensor(scaler_X.transform(X_train), dtype=torch.float32)
    X_val_t = torch.tensor(scaler_X.transform(X_val), dtype=torch.float32)
    X_test_t = torch.tensor(scaler_X.transform(X_test), dtype=torch.float32).to(DEVICE).contiguous()

    # Apply Domain mapping factor to the physical Targets to mathematically align Loss gradients
    y_train_t = torch.tensor(np.column_stack([
        scaler_y_price.transform(y_train[:, 0].reshape(-1, 1)).flatten(), 
        y_train[:, 1] * domain_scale_factor
    ]), dtype=torch.float32)
    
    y_val_t = torch.tensor(np.column_stack([
        scaler_y_price.transform(y_val[:, 0].reshape(-1, 1)).flatten(), 
        y_val[:, 1] * domain_scale_factor
    ]), dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=Params.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=Params.BATCH_SIZE, shuffle=False)

    model = AsianANN().to(DEVICE)
    train_losses, val_losses = train_dml_model(model, train_loader, val_loader)

    print("\n--- INITIATING UNASSAILABLE OUT-OF-SAMPLE STRESS TEST ---")
    model.eval()
    X_test_t.requires_grad_(True)
    preds_scaled = model(X_test_t)
    
    preds_price = scaler_y_price.inverse_transform(preds_scaled.detach().cpu().numpy())
    true_price = y_test[:, 0].reshape(-1, 1)
    
    grads = torch.autograd.grad(
        outputs=preds_scaled, inputs=X_test_t,
        grad_outputs=torch.ones_like(preds_scaled),
        create_graph=False
    )[0]
    
    # Inverted Chain Rule: Map Autograd's normalized derivative back to Physical Finance space
    pred_delta = (grads[:, 0].detach().cpu().numpy().reshape(-1, 1)) * physical_delta_scale
    true_delta = y_test[:, 1].reshape(-1, 1)

    mse_price = np.mean((preds_price - true_price) ** 2)
    mae_price = mean_absolute_error(true_price, preds_price)
    r2_price = r2_score(true_price, preds_price)
    l_inf_price = np.max(np.abs(preds_price - true_price))

    mse_delta = np.mean((pred_delta - true_delta) ** 2)
    mae_delta = mean_absolute_error(true_delta, pred_delta)
    r2_delta = r2_score(true_delta, pred_delta)
    l_inf_delta = np.max(np.abs(pred_delta - true_delta))

    print(f"\n" + "="*60)
    print(f"GLOBAL OUT-OF-SAMPLE STATISTICAL METRICS (N={len(y_test)})")
    print(f"="*60)
    print(f"Pricing Network:")
    print(f"  - R-Squared  : {r2_price:.6f}")
    print(f"  - MSE        : {mse_price:.2e}")
    print(f"  - MAE        : {mae_price:.4f}")
    print(f"  - L-Infinity : {l_inf_price:.4f} (Max Worst-Case Error)")
    print(f"Hedging Network (Delta):")
    print(f"  - R-Squared  : {r2_delta:.6f}")
    print(f"  - MSE        : {mse_delta:.2e}")
    print(f"  - MAE        : {mae_delta:.4f}")
    print(f"  - L-Infinity : {l_inf_delta:.4f} (Max Worst-Case Error)")
    print(f"="*60)

    evaluate_moneyness_stratified(X_test[:, 0], true_price.flatten(), preds_price.flatten(), true_delta.flatten(), pred_delta.flatten())
    plot_results(train_losses, val_losses, true_price, preds_price, r2_price, true_delta, pred_delta, mse_delta, r2_delta)
    generate_thesis_visualizations(model, scaler_X, scaler_y_price, physical_delta_scale, true_price, preds_price, X_test)

if __name__ == "__main__":
    main()