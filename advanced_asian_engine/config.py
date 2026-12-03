import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

def get_device():
    # ACADEMIC FIX: PyTorch's Apple MPS backend has a known C++ compiler bug 
    # when computing Double-Backward Autograd (Hessian matrices) for Softplus.
    # We strictly bypass the GPU and route the complex mathematical graphs 
    # through the M1 CPU, which is mathematically flawless and highly optimized.
    if torch.cuda.is_available():
        print("Hardware Accelerator: NVIDIA CUDA")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return torch.device('cuda')
    
    print("Hardware Accelerator: Apple M1 CPU (Safely Bypassing MPS Double-Backward Bug)")
    return torch.device('cpu')

DEVICE = get_device()

class Params:
    SOBOL_M = 16             # 65,536 samples (Optimal for fast, flawless CPU execution)
    N_SAMPLES = 2**SOBOL_M   
    N_PATHS = 2048           
    N_STEPS = 50            
    T_TOTAL = 1.0            
    CHUNK_SIZE = 1024         
    
    S_K_BOUNDS = [0.6, 1.4]
    A_K_BOUNDS = [0.6, 1.4]
    TAU_BOUNDS = [0.05, 1.0] 
    R_BOUNDS = [0.01, 0.08]
    SIGMA_BOUNDS = [0.1, 0.4]

    INPUT_DIM = 5            
    HIDDEN_UNITS = 256       
    NUM_LAYERS = 4           
    
    BATCH_SIZE = 2048        
    EPOCHS = 100             
    LR_INIT = 1e-3           
    WEIGHT_DECAY = 1e-5      
    ALPHA = 1.0              
    GRAD_CLIP = 1.0          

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