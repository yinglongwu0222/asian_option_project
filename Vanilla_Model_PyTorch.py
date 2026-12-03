import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import scipy.stats.qmc as qmc
import matplotlib.pyplot as plt
import seaborn as sns
import copy
import os
import math
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from torch.utils.data import TensorDataset, DataLoader
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# ACADEMIC CONFIGURATION & HARDWARE
# ============================================================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

def get_device():
    # Safely bypasses Apple MPS Softplus Double-Backward compiler bug
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')

DEVICE = get_device()

# Global LaTeX Plotting Aesthetics matching Stage 2
def setup_plotting():
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'serif'],
        'font.size': 14,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'axes.unicode_minus': False,
        'figure.figsize': (14, 10),
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    })

# ============================================================================
# 1. ANALYTICAL DATA GENERATOR (BLACK-SCHOLES)
# ============================================================================
class BlackScholesDataGenerator:
    """
    Generates exact analytical pricing and Greek datasets for European Call Options.
    Acts as the ground-truth benchmark to validate the Differential Machine Learning framework.
    """
    def __init__(self, n_samples=65536):
        self.n_samples = n_samples

    def generate_data(self):
        print(f"Generating {self.n_samples} Black-Scholes analytical samples via Sobol QMC...")
        
        sampler = qmc.Sobol(d=4, scramble=True, seed=SEED)
        sample = sampler.random_base2(m=int(np.log2(self.n_samples)))
        
        # S/K directly aligns the derivative scaling with the Asian Option framework
        S_K = (0.6 + sample[:, 0] * (1.4 - 0.6)).astype(np.float32)
        tau = (0.05 + sample[:, 1] * (1.0 - 0.05)).astype(np.float32)
        r = (0.01 + sample[:, 2] * (0.08 - 0.01)).astype(np.float32)
        sigma = (0.1 + sample[:, 3] * (0.4 - 0.1)).astype(np.float32)

        # Exact Analytical Formulas
        d1 = (np.log(S_K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
        d2 = d1 - sigma * np.sqrt(tau)
        
        # V/K (Normalized Price)
        V_K = S_K * norm.cdf(d1) - np.exp(-r * tau) * norm.cdf(d2)
        
        # First Derivative (Delta)
        delta = norm.cdf(d1)
        
        # Second Derivative (Normalized Gamma: K * Gamma)
        gamma_norm = norm.pdf(d1) / (S_K * sigma * np.sqrt(tau))

        return S_K, tau, r, sigma, V_K.astype(np.float32), delta.astype(np.float32), gamma_norm.astype(np.float32)


# ============================================================================
# 2. NEURAL NETWORK ARCHITECTURE
# ============================================================================
class VanillaANN(nn.Module):
    """Deep Wide MLP with strictly Softplus activations for C^infty smooth Greeks."""
    def __init__(self):
        super(VanillaANN, self).__init__()
        # Input Dim = 4: [S_t/K, tau, r, sigma]
        self.model = nn.Sequential(
            nn.Linear(4, 256), nn.Softplus(),
            nn.Linear(256, 256), nn.Softplus(),
            nn.Linear(256, 256), nn.Softplus(),
            nn.Linear(256, 256), nn.Softplus(),
            nn.Linear(256, 1)
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.model(x)

# ============================================================================
# 3. DIFFERENTIAL MACHINE LEARNING TRAINING LOOP
# ============================================================================
def train_dml_baseline(model, train_loader, val_loader, epochs=150):
    print(f"\n=== Training Vanilla Differential ML Model on {DEVICE} ===")
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        nan_detected = False

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(DEVICE, non_blocking=True).contiguous()
            batch_y = batch_y.to(DEVICE, non_blocking=True).contiguous()
            
            target_price = batch_y[:, 0].unsqueeze(1)
            target_delta = batch_y[:, 1].unsqueeze(1)

            batch_X.requires_grad_(True)
            optimizer.zero_grad(set_to_none=True)
            
            outputs = model(batch_X)
            loss_price = criterion(outputs, target_price)
            
            # Autograd Reverse-Mode AD for Delta extraction
            grads = torch.autograd.grad(
                outputs=outputs, inputs=batch_X,
                grad_outputs=torch.ones_like(outputs),
                create_graph=True, retain_graph=True
            )[0]
            
            pred_delta = grads[:, 0].unsqueeze(1)
            loss_delta = criterion(pred_delta, target_delta)
            
            # Joint DML Loss (Alpha = 1.0)
            loss = loss_price + loss_delta
            
            if torch.isnan(loss) or torch.isinf(loss):
                nan_detected = True
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item() * batch_X.size(0)
            batch_X.requires_grad_(False)

        if nan_detected:
            model.load_state_dict(best_weights)
            optimizer.zero_grad(set_to_none=True)
            for g in optimizer.param_groups:
                g['lr'] *= 0.5
            continue

        # Validation
        model.eval()
        val_loss_total = 0.0
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(DEVICE, non_blocking=True).contiguous()
            batch_y = batch_y.to(DEVICE, non_blocking=True).contiguous()
            batch_X.requires_grad_(True)
            
            with torch.set_grad_enabled(True):
                val_outputs = model(batch_X)
                val_grads = torch.autograd.grad(
                    outputs=val_outputs, inputs=batch_X,
                    grad_outputs=torch.ones_like(val_outputs),
                    create_graph=False 
                )[0]
                
            v_pred_delta = val_grads[:, 0].unsqueeze(1)
            v_loss = criterion(val_outputs, batch_y[:, 0].unsqueeze(1)) + criterion(v_pred_delta, batch_y[:, 1].unsqueeze(1))
            val_loss_total += v_loss.item() * batch_X.size(0)

        avg_train = epoch_loss / len(train_loader.dataset)
        avg_val = val_loss_total / len(val_loader.dataset)
        train_losses.append(avg_train)
        val_losses.append(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        scheduler.step(avg_val)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:3d}/{epochs}] | Train: {avg_train:.4e} | Val: {avg_val:.4e} | LR: {optimizer.param_groups[0]['lr']:.2e}")
            
        if patience_counter >= 30:
            print("\nEarly Stopping triggered.")
            break

    model.load_state_dict(best_weights)
    model.to(DEVICE)
    return train_losses, val_losses

def evaluate_moneyness_stratified(S_K_test, true_price, preds_price, true_delta, pred_delta):
    print("\n" + "="*80)
    print("MONEYNESS-STRATIFIED PERFORMANCE ANALYSIS (BASELINE EUROPEAN OPTION)")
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


# ============================================================================
# 4. EXECUTION & VISUALIZATION
# ============================================================================
def main():
    print("=" * 80)
    print("PHASE 1: EUROPEAN OPTION BASELINE (DIFFERENTIAL ML VALIDATION)")
    print("=" * 80)
    
    # 1. Generate Data
    generator = BlackScholesDataGenerator()
    S_K, tau, r, sigma, V_K, delta_true, gamma_true = generator.generate_data()
    
    X = np.column_stack([S_K, tau, r, sigma])
    y_combined = np.column_stack([V_K, delta_true])

    X_temp, X_test, y_temp, y_test = train_test_split(X, y_combined, test_size=0.1, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=1/9, random_state=SEED)
    _, gamma_test = train_test_split(gamma_true, test_size=0.1, random_state=SEED)

    # 2. Scaling & Domain Mapping
    scaler_X = StandardScaler().fit(X_train)
    scaler_y_price = StandardScaler().fit(y_train[:, 0].reshape(-1, 1))

    domain_scale_factor = float(scaler_X.scale_[0] / scaler_y_price.scale_[0])
    physical_delta_scale = float(scaler_y_price.scale_[0] / scaler_X.scale_[0])
    physical_gamma_scale = float(scaler_y_price.scale_[0] / (scaler_X.scale_[0] ** 2))

    X_train_t = torch.tensor(scaler_X.transform(X_train), dtype=torch.float32)
    X_val_t = torch.tensor(scaler_X.transform(X_val), dtype=torch.float32)
    X_test_t = torch.tensor(scaler_X.transform(X_test), dtype=torch.float32).to(DEVICE)

    # Scale labels for Differential Loss alignment
    y_train_t = torch.tensor(np.column_stack([
        scaler_y_price.transform(y_train[:, 0].reshape(-1, 1)).flatten(), 
        y_train[:, 1] * domain_scale_factor
    ]), dtype=torch.float32)
    
    y_val_t = torch.tensor(np.column_stack([
        scaler_y_price.transform(y_val[:, 0].reshape(-1, 1)).flatten(), 
        y_val[:, 1] * domain_scale_factor
    ]), dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=2048, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=2048, shuffle=False)

    # 3. Train Model
    model = VanillaANN().to(DEVICE)
    train_losses, val_losses = train_dml_baseline(model, train_loader, val_loader)

    # 4. Out-of-Sample Evaluation
    model.eval()
    X_test_t.requires_grad_(True)
    preds_scaled = model(X_test_t)
    
    preds_price = scaler_y_price.inverse_transform(preds_scaled.detach().cpu().numpy()).flatten()
    true_price = y_test[:, 0]
    
    grads = torch.autograd.grad(outputs=preds_scaled, inputs=X_test_t, grad_outputs=torch.ones_like(preds_scaled), create_graph=True)[0]
    pred_delta = (grads[:, 0].detach().cpu().numpy().flatten()) * physical_delta_scale
    true_delta = y_test[:, 1]
    
    hessian = torch.autograd.grad(outputs=grads[:, 0], inputs=X_test_t, grad_outputs=torch.ones_like(grads[:, 0]), create_graph=False)[0]
    pred_gamma = (hessian[:, 0].detach().cpu().numpy().flatten()) * physical_gamma_scale

    mse_price = np.mean((preds_price - true_price) ** 2)
    r2_price = r2_score(true_price, preds_price)
    mse_delta = np.mean((pred_delta - true_delta) ** 2)
    r2_delta = r2_score(true_delta, pred_delta)
    mse_gamma = np.mean((pred_gamma - gamma_test) ** 2)
    r2_gamma = r2_score(gamma_test, pred_gamma)

    print("\n" + "="*60)
    print("BASELINE OUT-OF-SAMPLE STATISTICAL METRICS")
    print("="*60)
    print(f"Price R-Squared : {r2_price:.6f}")
    print(f"Price MSE       : {mse_price:.2e}")
    print(f"Delta R-Squared : {r2_delta:.6f}")
    print(f"Delta MSE       : {mse_delta:.2e}")
    print(f"Gamma R-Squared : {r2_gamma:.6f}")
    print(f"Gamma MSE       : {mse_gamma:.2e}")
    print("="*60)

    evaluate_moneyness_stratified(X_test[:, 0], true_price, preds_price, true_delta, pred_delta)

    # 5. Thesis Visualizations (Analytical BS vs Autograd NN)
    setup_plotting()
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))
    S_range = np.linspace(0.6, 1.4, 200)
    taus = [0.1, 0.5, 1.0]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for tau, col in zip(taus, colors):
        synth_X = np.column_stack([S_range, np.full_like(S_range, tau), np.full_like(S_range, 0.05), np.full_like(S_range, 0.20)])
        
        # Black Scholes Analytical Truth for Solid Lines
        d1 = (np.log(S_range) + (0.05 + 0.5 * 0.2**2) * tau) / (0.2 * np.sqrt(tau))
        d2 = d1 - 0.2 * np.sqrt(tau)
        bs_price = S_range * norm.cdf(d1) - np.exp(-0.05 * tau) * norm.cdf(d2)
        bs_delta = norm.cdf(d1)
        bs_gamma = norm.pdf(d1) / (S_range * 0.2 * np.sqrt(tau))

        # Neural Network Output for Dots
        synth_X_t = torch.tensor(scaler_X.transform(synth_X), dtype=torch.float32).to(DEVICE)
        synth_X_t.requires_grad_(True)
        nn_scaled = model(synth_X_t)
        
        nn_price = scaler_y_price.inverse_transform(nn_scaled.detach().cpu().numpy()).flatten()
        
        nn_grad = torch.autograd.grad(outputs=nn_scaled, inputs=synth_X_t, grad_outputs=torch.ones_like(nn_scaled), create_graph=True)[0]
        nn_delta = (nn_grad[:, 0].detach().cpu().numpy().flatten()) * physical_delta_scale
        
        nn_hess = torch.autograd.grad(outputs=nn_grad[:, 0], inputs=synth_X_t, grad_outputs=torch.ones_like(nn_grad[:, 0]), create_graph=False)[0]
        nn_gamma = (nn_hess[:, 0].detach().cpu().numpy().flatten()) * physical_gamma_scale

        ax1.plot(S_range, bs_price, color=col, linewidth=2.5, label=rf'BS $\tau={tau}$')
        ax1.plot(S_range[::5], nn_price[::5], 'o', color=col, alpha=0.6, markersize=5, label=rf'NN $\tau={tau}$')
        
        ax2.plot(S_range, bs_delta, color=col, linewidth=2.5)
        ax2.plot(S_range[::5], nn_delta[::5], 'o', color=col, alpha=0.6, markersize=5)
        
        ax3.plot(S_range, bs_gamma, color=col, linewidth=2.5)
        ax3.plot(S_range[::5], nn_gamma[::5], 'o', color=col, alpha=0.6, markersize=5)

    ax1.set_title(r'Price ($V/K$): Analytical vs Neural')
    ax1.set_xlabel(r'Spot Moneyness ($S_t/K$)')
    ax1.legend()
    
    ax2.set_title(r'Delta ($\Delta$): Analytical vs Autograd')
    ax2.set_xlabel(r'Spot Moneyness ($S_t/K$)')
    
    ax3.set_title(r'Gamma ($K \cdot \Gamma$): Analytical vs Double-Autograd')
    ax3.set_xlabel(r'Spot Moneyness ($S_t/K$)')

    plt.suptitle(r'Phase 1: Validation of Differential Architecture on European Options', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(script_dir, 'vanilla_baseline_validation.pdf'), format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved Validation Baseline Graph to {script_dir}")

if __name__ == "__main__":
    main()