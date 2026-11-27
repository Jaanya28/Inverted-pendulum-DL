"""Small causal sequence estimators. All predictions use the last window step."""
import torch
from torch import nn

class GRUEstimator(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_layers=1, output_size=2, dropout=0.):
        super().__init__()
        self.rnn = nn.GRU(input_size,hidden_size,num_layers,batch_first=True,
                          dropout=dropout if num_layers>1 else 0.)
        self.head = nn.Sequential(nn.Linear(hidden_size,16),nn.ReLU(),nn.Dropout(dropout),nn.Linear(16,output_size))
    def forward(self,x):
        z,_ = self.rnn(x)
        return self.head(z[:,-1])

class SequenceEstimator(nn.Module):
    def __init__(self, kind, input_size, length, hidden=32, layers=1, output_size=2, dropout=0.):
        super().__init__()
        self.kind = kind
        if kind == 'lstm':
            self.encoder = nn.LSTM(input_size,hidden,layers,batch_first=True,dropout=dropout if layers>1 else 0.)
            width = hidden
        elif kind == 'cnn':
            # No data beyond the window endpoint is ever supplied.
            self.encoder = nn.Sequential(nn.Conv1d(input_size,hidden,5,padding=2),nn.ReLU(),
                nn.Conv1d(hidden,hidden,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
            width = hidden
        else:
            self.encoder = nn.Identity()
            width = input_size if kind == 'mlp' else input_size*length
        self.head = nn.Sequential(nn.Linear(width,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,output_size))
    def forward(self,x):
        if self.kind == 'lstm': z = self.encoder(x)[0][:,-1]
        elif self.kind == 'cnn': z = self.encoder(x.transpose(1,2)).squeeze(-1)
        elif self.kind == 'mlp': z = x[:,-1]
        else: z = x.flatten(1)
        return self.head(z)

def make_model(config, input_size, output_size):
    if config['kind'] == 'gru':
        return GRUEstimator(input_size,config['hidden'],config['layers'],output_size,config['dropout'])
    return SequenceEstimator(config['kind'],input_size,config['window'],config['hidden'],config['layers'],output_size,config['dropout'])
