import torch
import torch.nn as nn

class MultimodalTransformer(nn.Module):
    """
    Multi-Modal Transformer for Lip-Sync Deepfake Detection
    
    Architecture:
    1. Audio embedding layer (MFCC features)
    2. Video embedding layer (CNN lip features)
    3. Multi-head self-attention for temporal modeling
    4. Cross-modal attention for audio-visual synchronization
    5. Classification head
    """
    
    def __init__(self, audio_dim, video_dim, hidden_dim=128, num_heads=8, num_layers=2, dropout=0.1):
        super(MultimodalTransformer, self).__init__()
        
        self.audio_dim = audio_dim
        self.video_dim = video_dim
        self.hidden_dim = hidden_dim
        
        # Audio feature embedding
        self.audio_fc = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Video feature embedding
        self.video_fc = nn.Sequential(
            nn.Linear(video_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Combined embedding dimension
        combined_dim = hidden_dim * 2
        
        # Transformer encoder for temporal modeling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=combined_dim,
            nhead=num_heads,
            dim_feedforward=combined_dim * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Cross-modal attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=combined_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)  # Binary classification: Real vs Fake
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(combined_dim)
        
    def forward(self, audio, video):
        """
        Forward pass
        
        Args:
            audio: Audio features (batch_size, audio_dim)
            video: Video features (batch_size, video_dim)
        
        Returns:
            logits: Classification logits (batch_size, 2)
        """
        # Embed audio and video features
        audio_emb = self.audio_fc(audio)  # (batch_size, hidden_dim)
        video_emb = self.video_fc(video)  # (batch_size, hidden_dim)
        
        # Concatenate audio and video embeddings
        combined = torch.cat((audio_emb, video_emb), dim=1)  # (batch_size, hidden_dim*2)
        
        # Add sequence dimension for transformer
        combined = combined.unsqueeze(1)  # (batch_size, 1, hidden_dim*2)
        
        # Apply transformer encoder for temporal modeling
        transformer_out = self.transformer(combined)  # (batch_size, 1, hidden_dim*2)
        
        # Apply cross-modal attention
        attn_out, attn_weights = self.cross_attention(
            transformer_out,
            transformer_out,
            transformer_out
        )
        
        # Residual connection and layer normalization
        output = self.layer_norm(transformer_out + attn_out)
        
        # Remove sequence dimension
        output = output.squeeze(1)  # (batch_size, hidden_dim*2)
        
        # Classification
        logits = self.classifier(output)  # (batch_size, 2)
        
        return logits
    
    def get_attention_weights(self, audio, video):
        """
        Get attention weights for visualization
        
        Returns:
            attention weights from cross-modal attention
        """
        with torch.no_grad():
            audio_emb = self.audio_fc(audio)
            video_emb = self.video_fc(video)
            combined = torch.cat((audio_emb, video_emb), dim=1).unsqueeze(1)
            transformer_out = self.transformer(combined)
            
            _, attn_weights = self.cross_attention(
                transformer_out,
                transformer_out,
                transformer_out
            )
            
            return attn_weights


class EnhancedMultimodalTransformer(nn.Module):
    """
    Enhanced version with temporal sequence modeling
    """
    
    def __init__(self, audio_dim, video_dim, seq_length=30, hidden_dim=128, num_heads=8, num_layers=3, dropout=0.1):
        super(EnhancedMultimodalTransformer, self).__init__()
        
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        
        # Audio sequence embedding
        self.audio_embedding = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Video sequence embedding
        self.video_embedding = nn.Sequential(
            nn.Linear(video_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(hidden_dim * 2, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim * 2,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )
    
    def forward(self, audio_seq, video_seq):
        """
        Forward pass with sequence input
        
        Args:
            audio_seq: (batch_size, seq_length, audio_dim)
            video_seq: (batch_size, seq_length, video_dim)
        """
        # Embed sequences
        audio_emb = self.audio_embedding(audio_seq)
        video_emb = self.video_embedding(video_seq)
        
        # Concatenate
        combined = torch.cat((audio_emb, video_emb), dim=2)
        
        # Add positional encoding
        combined = self.positional_encoding(combined)
        
        # Transformer
        transformer_out = self.transformer(combined)
        
        # Global pooling
        pooled = transformer_out.transpose(1, 2)  # (batch, features, seq)
        pooled = self.global_pool(pooled).squeeze(2)  # (batch, features)
        
        # Classification
        logits = self.classifier(pooled)
        
        return logits


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
