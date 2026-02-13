"""
Vanilla RNN Seq2Seq Model
"""

import torch
import torch.nn as nn
import random


class RNNEncoder(nn.Module):
    """Vanilla RNN Encoder"""
    
    def __init__(self, input_size, embedding_dim, hidden_dim, num_layers=1, dropout=0.3):
        """
        Initialize RNN encoder.
        
        Args:
            input_size: Size of source vocabulary
            embedding_dim: Dimension of embeddings
            hidden_dim: Dimension of hidden state
            num_layers: Number of RNN layers
            dropout: Dropout probability
        """
        super(RNNEncoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(input_size, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, src, src_lengths):
        """
        Forward pass.
        
        Args:
            src: Source sequences [batch_size, src_len]
            src_lengths: Lengths of source sequences [batch_size]
        
        Returns:
            outputs: RNN outputs [batch_size, src_len, hidden_dim]
            hidden: Final hidden state [num_layers, batch_size, hidden_dim]
        """
        # Embed source
        embedded = self.dropout(self.embedding(src))  # [batch, src_len, emb_dim]
        
        # Pack padded sequence
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # RNN forward
        packed_outputs, hidden = self.rnn(packed)
        
        # Unpack
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        
        return outputs, hidden


class RNNDecoder(nn.Module):
    """Vanilla RNN Decoder"""
    
    def __init__(self, output_size, embedding_dim, hidden_dim, num_layers=1, dropout=0.3):
        """
        Initialize RNN decoder.
        
        Args:
            output_size: Size of target vocabulary
            embedding_dim: Dimension of embeddings
            hidden_dim: Dimension of hidden state
            num_layers: Number of RNN layers
            dropout: Dropout probability
        """
        super(RNNDecoder, self).__init__()
        
        self.output_size = output_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(output_size, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc_out = nn.Linear(hidden_dim, output_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_token, hidden):
        """
        Forward pass for one time step.
        
        Args:
            input_token: Input token [batch_size, 1]
            hidden: Hidden state [num_layers, batch_size, hidden_dim]
        
        Returns:
            output: Output logits [batch_size, output_size]
            hidden: Updated hidden state [num_layers, batch_size, hidden_dim]
        """
        # Embed input
        embedded = self.dropout(self.embedding(input_token))  # [batch, 1, emb_dim]
        
        # RNN forward
        output, hidden = self.rnn(embedded, hidden)  # output: [batch, 1, hidden]
        
        # Prediction
        prediction = self.fc_out(output.squeeze(1))  # [batch, output_size]
        
        return prediction, hidden


class VanillaRNNSeq2Seq(nn.Module):
    """Vanilla RNN Seq2Seq Model"""
    
    def __init__(self, encoder, decoder, device):
        """
        Initialize Seq2Seq model.
        
        Args:
            encoder: Encoder module
            decoder: Decoder module
            device: Device to run on
        """
        super(VanillaRNNSeq2Seq, self).__init__()
        
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    
    def forward(self, src, src_lengths, tgt, teacher_forcing_ratio=0.5):
        """
        Forward pass.
        
        Args:
            src: Source sequences [batch_size, src_len]
            src_lengths: Source lengths [batch_size]
            tgt: Target sequences [batch_size, tgt_len]
            teacher_forcing_ratio: Probability of using teacher forcing
        
        Returns:
            outputs: Predicted logits [batch_size, tgt_len, output_size]
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.output_size
        
        # Tensor to store decoder outputs
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)
        
        # Encode source
        _, hidden = self.encoder(src, src_lengths)
        
        # First input to decoder is SOS token
        input_token = tgt[:, 0].unsqueeze(1)  # [batch, 1]
        
        # Decode
        for t in range(1, tgt_len):
            output, hidden = self.decoder(input_token, hidden)
            outputs[:, t, :] = output
            
            # Teacher forcing
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1).unsqueeze(1)
            input_token = tgt[:, t].unsqueeze(1) if teacher_force else top1
        
        return outputs
    
    def generate(self, src, src_lengths, max_length, sos_idx, eos_idx):
        """
        Generate sequence (inference mode).
        
        Args:
            src: Source sequence [batch_size, src_len]
            src_lengths: Source lengths [batch_size]
            max_length: Maximum generation length
            sos_idx: Start of sequence index
            eos_idx: End of sequence index
        
        Returns:
            generated: Generated sequences [batch_size, max_length]
        """
        batch_size = src.size(0)
        
        # Encode
        _, hidden = self.encoder(src, src_lengths)
        
        # Start with SOS
        input_token = torch.full((batch_size, 1), sos_idx, dtype=torch.long).to(self.device)
        
        generated = []
        
        for _ in range(max_length):
            output, hidden = self.decoder(input_token, hidden)
            top1 = output.argmax(1).unsqueeze(1)
            generated.append(top1)
            input_token = top1
        
        generated = torch.cat(generated, dim=1)  # [batch, max_len]
        
        return generated
