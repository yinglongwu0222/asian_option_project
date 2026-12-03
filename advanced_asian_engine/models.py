import torch.nn as nn
from advanced_asian_engine.config import Params

class AsianANN(nn.Module):
    def __init__(self):
        super(AsianANN, self).__init__()
        layers = []
        layers.append(nn.Linear(Params.INPUT_DIM, Params.HIDDEN_UNITS))
        layers.append(nn.Softplus())
        
        for _ in range(Params.NUM_LAYERS - 1):
            layers.append(nn.Linear(Params.HIDDEN_UNITS, Params.HIDDEN_UNITS))
            layers.append(nn.Softplus())
            
        layers.append(nn.Linear(Params.HIDDEN_UNITS, 1))
        
        self.model = nn.Sequential(*layers)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.model(x)