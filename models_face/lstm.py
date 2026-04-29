import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # Project and reshape for multi-head
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        # Apply attention and reshape back
        context = torch.matmul(attention, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        
        return self.out_proj(context)

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.5, num_heads=4):
        super().__init__()
        
        # Layer normalization for better training stability
        self.input_norm = nn.LayerNorm(input_size)
        
        # Stacked bidirectional LSTMs with residual connections
        self.lstm_layers = nn.ModuleList()
        for i in range(num_layers):
            bidirectional = True
            layer_input_size = input_size if i == 0 else hidden_size * 2  # *2 for bidirectional
            self.lstm_layers.append(
                nn.LSTM(
                    layer_input_size,
                    hidden_size,
                    1,  # single layer, we'll stack manually
                    batch_first=True,
                    bidirectional=bidirectional,
                    dropout=0 if i == num_layers-1 else dropout
                )
            )
        
        # Multi-head self-attention
        self.attention = MultiHeadAttention(hidden_size * 2, num_heads, dropout)
        
        # Temporal convolution for local patterns
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_size * 2, hidden_size * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Squeeze-and-Excitation block for feature recalibration
        self.se_block = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_size * 2, hidden_size * 2 // 4),
            nn.ReLU(),
            nn.Linear(hidden_size * 2 // 4, hidden_size * 2),
            nn.Sigmoid()
        )
        
        # Classifier with progressive dimensionality reduction
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(16, 1)
        )
        
    def forward(self, x):
        # Input normalization
        x = self.input_norm(x)
        
        # Stacked LSTM with residual connections
        lstm_out = x
        for i, lstm in enumerate(self.lstm_layers):
            lstm_out, _ = lstm(lstm_out)
            if i < len(self.lstm_layers) - 1:
                # Residual connection if dimensions match
                if lstm_out.shape[-1] == x.shape[-1]:
                    lstm_out = lstm_out + x
                x = lstm_out
        
        # Apply attention
        attended = self.attention(lstm_out)
        
        # Temporal convolution (transpose for Conv1d)
        conv_input = attended.transpose(1, 2)
        conv_out = self.temporal_conv(conv_input)
        
        # Squeeze-and-Excitation
        se_weights = self.se_block(conv_out)
        se_out = conv_out * se_weights.unsqueeze(-1)
        
        # Global pooling (both mean and max)
        mean_pool = se_out.mean(dim=-1)
        max_pool = se_out.max(dim=-1)[0]
        features = mean_pool + max_pool  # Combine both
        
        # Classify
        return self.classifier(features).squeeze(1)