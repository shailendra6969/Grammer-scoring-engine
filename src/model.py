import torch
import torch.nn as nn

class HybridModel(nn.Module):
    def __init__(self, audio_dim, text_dim):
        super(HybridModel, self).__init__()
        
        # Audio Branch
        self.audio_branch = nn.Sequential(
            nn.Linear(audio_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        
        # Text Branch
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2)
        )
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(64 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # Output score
        )
        
    def forward(self, audio_input, text_input):
        x1 = self.audio_branch(audio_input)
        x2 = self.text_branch(text_input)
        
        merged = torch.cat((x1, x2), dim=1)
        output = self.fusion(merged)
        return output
