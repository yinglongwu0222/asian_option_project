# Path-Dependent Option Pricing and Hedging within a Deep Learning Framework: The Case of Arithmetic Asian Options

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Institution](https://img.shields.io/badge/LMU_Munich-Financial_Mathematics-00883A.svg)](https://www.lmu.de/)
[![Status](https://img.shields.io/badge/Status-Submitted_for_Grading-blue.svg)](#)
[![LinkedIn](https://img.shields.io/badge/Connect-LinkedIn-0A66C2.svg)](https://www.linkedin.com/in/yinglongwu/)

**Author:** Yinglong Wu  
**Supervisor:** Prof. Dr. Gero Junike  
**Degree:** M.Sc. Financial and Insurance Mathematics  
**Affiliation:** Ludwig-Maximilians-Universität München (LMU)  
**Context:** Master's Thesis Codebase  
**Domain:** Quantitative Finance, Stochastic Calculus & Differential Machine Learning    

> **🟢 Open for Opportunities:** As my Master's studies are concluding, I am actively seeking full-time **Quantitative Researcher / Quant Developer / AI Algorithm Engineer** roles globally. If you are interested in discussing this research, mathematical modeling, or potential career opportunities, please feel free to reach out via [LinkedIn](https://www.linkedin.com/in/yinglongwu/).

---

## 📥 Academic Publications
*(Note: To maintain academic integrity, the full thesis manuscript and defense presentation slides will be uploaded to the `docs/` directory of this repository immediately following the official release of the final grade.)*

---

## 📖 Project Overview
This repository contains the complete computational framework for the thesis *"Path-Dependent Option Pricing and Hedging within a Deep Learning Framework: The Case of Arithmetic Asian Options"*.

Standard neural networks strictly optimized via Mean Squared Error ($L^2$ norm) act as pure spatial curve-fitters. Consequently, they struggle to price path-dependent financial derivatives because they fundamentally violate the Markov property and produce mathematically jagged, discontinuous Greeks (sensitivities) when differentiated.

This project solves these structural biases by engineering a **Differential Machine Learning (DML)** framework. By applying a Markovian projection and dimensionless scaling, we transition the network's optimization into a **Sobolev space ($W^{1,2}$)**. Utilizing strictly feedforward deep MLPs equipped with $C^\infty$ `Softplus` activations, the network natively learns the continuous isomorphic topology of the underlying Stochastic Differential Equation (SDE). This allows for the analytically pristine extraction of First-Order (Delta $\Delta$) and Second-Order (Gamma $\Gamma$) derivatives natively via Reverse-Mode Automatic Differentiation (`torch.autograd`), bridging the gap between deep learning speed and stochastic calculus rigor.

---

## 🚀 Core Mathematical & Engineering Innovations
* **Real-Time Inference (~3000x Speedup):** Benchmarked against a high-precision Monte Carlo engine (45.0 seconds), the neural surrogate evaluates $10,000$ independent market states via highly vectorized matrix multiplications in **$\sim 15.0$ milliseconds**, resolving the computational bottleneck for high-frequency dynamic hedging.
* **Tail-Risk Bounds via Extreme Value Theory (EVT):** Upgraded model risk evaluation from average metrics to institutional worst-case bounds. Applied the **Pickands-Balkema-de Haan Theorem** to statistically prove the out-of-sample errors reside in the Weibull domain ($\xi < 0$), establishing a strict theoretical $L^\infty$-norm bound ($x^* \approx 0.0087$) for the maximum absolute error.
* **Broadie-Glasserman Pathwise Derivatives:** Exact, mathematically rigorous extraction of asymptotically low-bias Ground Truth labels for the continuous Asian Option Hedging Delta, eliminating finite-difference truncation bias.
* **Double-Autograd Gamma Extraction:** Strong empirical evidence of arbitrage-free, $C^\infty$ boundaries via the entirely **unsupervised** extraction of the second-order implied convexity (Hessian matrix $\mathcal{H}_{1,1}$).
* **Scrambled Sobol QMC Engine:** High-precision, 64-bit Monte Carlo simulation utilizing Antithetic Variates and Vectorized Trapezoidal integration (accelerating weak convergence to $\mathcal{O}(\Delta t^2)$).

---

## 🧮 Mathematical Framework
To force the neural manifold to inherit the SDE geometry, the framework minimizes the **Joint Differential Machine Learning (DML) Loss Function**, penalizing both the scalar pricing error and the spatial gradient error simultaneously:

$$ 
\mathcal{L}_{DML}(\theta) = \frac{1}{N}\sum_{i=1}^{N}(V_i - \hat{V}_\theta(X_i))^2 + \alpha\frac{1}{N}\sum_{i=1}^{N}(\Delta_{true,i} - \hat{\Delta}_\theta(X_i))^2 
$$

Explicit **Generalized Chain Rule Domain Mapping** bridges the standardized $\mathcal{N}(0,1)$ neural topology back to the physical financial measure for inference:

$$ 
\hat{\Delta}_\theta(X) = \left(\frac{\sigma_y}{\sigma_x}\right) \frac{\partial \tilde{V}_\theta}{\partial \tilde{x}}(\tilde{X}) \quad \text{and} \quad K \cdot \Gamma_{true} = \left(\frac{\sigma_y}{\sigma_x^2}\right) \frac{\partial^2 \tilde{V}_\theta}{\partial \tilde{x}^2}(\tilde{X}) 
$$

---

## 📂 Repository Structure
The project follows a strict "Baseline-to-Framework" architecture designed for institutional reproducibility. Running the code automatically generates the analysis in the `figures/` directory.

```text
asian_option_project/
├── advanced_asian_engine/         # PHASE 2: Differential Framework for Asian Options
│   ├── __init__.py                  
│   ├── config.py                  # Hardware routing and global hyperparameters
│   ├── data_generation.py         # QMC Monte Carlo and Pathwise Derivative Engine
│   ├── main.py                    # Framework execution and diagnostic generation
│   ├── models.py                  # Feedforward Softplus Neural Architecture
│   └── train.py                   # Joint Differential ML optimization loop
├── docs/                          # Academic publications (PDFs to be added post-grading)
├── figures/                       # High-resolution LaTeX-ready publication PDFs
│   ├── asian_ml_diagnostics.pdf
│   ├── thesis_1_error_moneyness.pdf
│   ├── thesis_2_cross_sections_gamma.pdf
│   ├── thesis_3_3d_surfaces.pdf
│   └── vanilla_baseline_validation.pdf
├── independent_sanity_check.py    # PHASE 3: Independent post-defense sanity check
├── Vanilla_Model_PyTorch.py       # PHASE 1: Baseline DML validation on European Options
├── requirements.txt               # Python environment dependencies
└── README.md                      # Project documentation and theoretical overview
```

---

## 💻 How to Run the Code

**1. Clone and Install Dependencies**  
Ensure you have Python 3.10+ installed.

```bash
git clone [https://github.com/yinglongwu0222/asian_option_project.git](https://github.com/yinglongwu0222/asian_option_project.git)
cd asian_option_project
pip install -r requirements.txt
```

**2. Phase 1: Baseline Validation (European Options)**  
To verify the fundamental Differential Machine Learning logic and the Hessian extraction against exact Black-Scholes analytical truths, run:

```bash
python Vanilla_Model_PyTorch.py
```

**3. Phase 2: Advanced Asian Option Framework**  
To execute the high-performance Monte Carlo engine and train the DML model on the path-dependent Arithmetic Asian Option, run the main script as a module from the project root:

```bash
python -m advanced_asian_engine.main
```

**4. Phase 3: Point-Wise Independent Sanity Check**  
To run a strict point-wise out-of-sample evaluation of the trained hedging sensitivities (Delta) under a canonical benchmark setting ($S_t=100, r=0$) across various states of moneyness, run:

```bash
python independent_sanity_check.py
```

---

## 📊 Results & Visual Diagnostics

The framework achieves highly competitive out-of-sample accuracy across a hold-out test set of 6,554 unobserved market scenarios. High-resolution PDF visualizations are generated and saved in the `figures/` directory.

| Metric / Feature | Validation Performance / Insight |
| :--- | :--- |
| **Computational Latency** | **15.0 ms** for $10,000$ queries ($\sim 3000\times$ faster than QMC Engine). |
| **Pricing Accuracy** | $R^2 > 0.9998$ |
| **Hedging Accuracy (Delta)** | $R^2 > 0.9993$ |
| **Institutional Tail-Risk Bound** | Mathematically bounded at theoretical **$L^\infty\text{-norm} \approx 0.0087$** (via PBdH Theorem & EVT framework). |
| **Unsupervised Gamma Continuity** | Successfully navigates the ATM Singularity ($S_t/K=1.0$) without gradient explosions, proving structural $C^\infty$ smoothness. |
| **Path-Dependent 3D Manifolds** | The shifting topological ridge of the Gamma manifold elegantly visualizes the network internalizing the path-dependent convexity. |

---

## 📚 Academic Citation

If you find this codebase or the mathematical derivations (Generalized Chain Rule Domain Mapping / EVT bounds) useful for your research, please consider citing:

```bibtex
@mastersthesis{Wu2026DiffML,
  author  = {Yinglong Wu},
  title   = {Path-Dependent Option Pricing and Hedging within a Deep Learning Framework: The Case of Arithmetic Asian Options},
  school  = {Ludwig-Maximilians-Universit{\"a}t M{\"u}nchen (LMU)},
  year    = {2026},
  type    = {Master's Thesis},
  url     = {[https://github.com/yinglongwu0222/asian_option_project](https://github.com/yinglongwu0222/asian_option_project)}
}
```

---

## ✉️ Contact

**LinkedIn:** [https://www.linkedin.com/in/yinglongwu/](https://www.linkedin.com/in/yinglongwu/)