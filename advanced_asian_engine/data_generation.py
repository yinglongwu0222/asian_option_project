import numpy as np
import scipy.stats.qmc as qmc
import gc
from advanced_asian_engine.config import Params, SEED

class AsianDataGenerator:
    def __init__(self):
        self.n_samples = Params.N_SAMPLES
        self.n_paths = Params.N_PATHS 
        self.n_steps = Params.N_STEPS
        self.T_total = Params.T_TOTAL

    def generate_data(self):
        print(f"\n--- INITIATING HIGH-PERFORMANCE MONTE CARLO ENGINE ---")
        print(f"Generating {self.n_samples} High-Precision Samples via Scrambled Sobol QMC...")
        print(f"Paths: {self.n_paths} | Steps: {self.n_steps} | Precision: Float64")
        
        sampler = qmc.Sobol(d=5, scramble=True, seed=SEED)
        sample = sampler.random_base2(m=Params.SOBOL_M)
        
        S_K = (Params.S_K_BOUNDS[0] + sample[:, 0] * (Params.S_K_BOUNDS[1] - Params.S_K_BOUNDS[0])).astype(np.float64)
        A_K = (Params.A_K_BOUNDS[0] + sample[:, 1] * (Params.A_K_BOUNDS[1] - Params.A_K_BOUNDS[0])).astype(np.float64)
        tau = (Params.TAU_BOUNDS[0] + sample[:, 2] * (Params.TAU_BOUNDS[1] - Params.TAU_BOUNDS[0])).astype(np.float64)
        r   = (Params.R_BOUNDS[0] + sample[:, 3] * (Params.R_BOUNDS[1] - Params.R_BOUNDS[0])).astype(np.float64)
        sigma=(Params.SIGMA_BOUNDS[0] + sample[:, 4] * (Params.SIGMA_BOUNDS[1] - Params.SIGMA_BOUNDS[0])).astype(np.float64)
        
        t_elapsed = self.T_total - tau
        prices = np.zeros(self.n_samples, dtype=np.float64)
        deltas = np.zeros(self.n_samples, dtype=np.float64)

        for i in range(0, self.n_samples, Params.CHUNK_SIZE):
            end_idx = min(i + Params.CHUNK_SIZE, self.n_samples)
            size = end_idx - i

            c_S = S_K[i:end_idx].reshape(-1, 1, 1)
            c_tau = tau[i:end_idx].reshape(-1, 1, 1)
            c_r = r[i:end_idx].reshape(-1, 1, 1)
            c_sig = sigma[i:end_idx].reshape(-1, 1, 1)
            c_A = A_K[i:end_idx].reshape(-1, 1)
            c_t = t_elapsed[i:end_idx].reshape(-1, 1)

            dt = c_tau / self.n_steps
            
            n_half = self.n_paths // 2
            Z_half = np.random.standard_normal((size, n_half, self.n_steps)).astype(np.float64)
            Z = np.concatenate([Z_half, -Z_half], axis=1) 
            
            drift = (c_r - 0.5 * c_sig**2) * dt
            diffusion = c_sig * np.sqrt(dt) * Z
            
            log_paths = np.log(c_S) + np.cumsum(drift + diffusion, axis=2)
            S_paths = np.exp(log_paths)

            trapz_integral = dt * (0.5 * c_S + np.sum(S_paths[:, :, :-1], axis=2, keepdims=True) + 0.5 * S_paths[:, :, -1:])
            Y_future = np.squeeze(trapz_integral, axis=2) 

            A_T = (c_t * c_A + Y_future) / self.T_total

            payoff = np.maximum(A_T - 1.0, 0.0)
            discount = np.exp(-c_r.flatten() * c_tau.flatten())
            V = discount * np.mean(payoff, axis=1)

            indicator = (A_T > 1.0).astype(np.float64)
            dA_T_dS_t = Y_future / (self.T_total * c_S.reshape(-1, 1))
            delta = discount * np.mean(indicator * dA_T_dS_t, axis=1)

            prices[i:end_idx] = V
            deltas[i:end_idx] = delta
            
            del Z_half, Z, drift, diffusion, log_paths, S_paths, trapz_integral, Y_future, A_T, payoff, indicator, dA_T_dS_t
            gc.collect()

        print("Float64 Monte Carlo Simulation completed.")
        return (S_K.astype(np.float32), A_K.astype(np.float32), tau.astype(np.float32), 
                r.astype(np.float32), sigma.astype(np.float32), 
                prices.astype(np.float32), deltas.astype(np.float32))