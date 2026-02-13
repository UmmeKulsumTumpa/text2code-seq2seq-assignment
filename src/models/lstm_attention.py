"""
LSTM with Attention Mechanism
Implements Bahdanau (additive) attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random


class BiLSTMEncoder(nn.Module):
    """Bidirectional LSTM Encoder for Attention Model"""
    
    def __init__(self, input_size, embedding_dim, hidden_dim, num_layers=1, dropout=0.3):
        """
        Initialize bidirectional LSTM encoder.
        
        Args:
            input_size: Size of source vocabulary
            embedding_dim: Dimension of embeddings
            hidden_dim: Dimension of hidden state (per direction)
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(BiLSTMEncoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(input_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        
        # Linear layers to convert bidirectional hidden/cell to decoder hidden/cell
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_cell = nn.Linear(hidden_dim * 2, hidden_dim)
    
    def forward(self, src, src_lengths):
        """
        Forward pass.
        
        Args:
            src: Source sequences [batch_size, src_len]
            src_lengths: Lengths of source sequences [batch_size]
        
        Returns:
            outputs: BiLSTM outputs [batch_size, src_len, hidden_dim*2]
            hidden: Hidden state for decoder [num_layers, batch_size, hidden_dim]
            cell: Cell state for decoder [num_layers, batch_size, hidden_dim]
        """
        # Embed source
        embedded = self.dropout(self.embedding(src))  # [batch, src_len, emb_dim]
        
        # Pack padded sequence
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # BiLSTM forward
        packed_outputs, (hidden, cell) = self.lstm(packed)
        
        # Unpack
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        # outputs: [batch, src_len, hidden_dim*2]
        
        # hidden/cell: [num_layers*2, batch, hidden_dim]
        # We need to combine forward and backward for each layer
        
        # Reshape hidden and cell
        # hidden: [num_layers*2, batch, hidden] -> [num_layers, 2, batch, hidden]
        hidden = hidden.view(self.num_layers, 2, -1, self.hidden_dim)
        cell = cell.view(self.num_layers, 2, -1, self.hidden_dim)
        
        # Concatenate forward and backward, then project
        # Take the last layer's forward and backward
        hidden_combined = torch.cat([hidden[-1, 0], hidden[-1, 1]], dim=1)  # [batch, hidden*2]
        cell_combined = torch.cat([cell[-1, 0], cell[-1, 1]], dim=1)  # [batch, hidden*2]
        
        # Project to decoder hidden dimension
        hidden_decoder = torch.tanh(self.fc_hidden(hidden_combined))  # [batch, hidden]
        cell_decoder = torch.tanh(self.fc_cell(cell_combined))  # [batch, hidden]
        
        # Reshape for decoder: [num_layers, batch, hidden]
        hidden_decoder = hidden_decoder.unsqueeze(0).repeat(self.num_layers, 1, 1)
        cell_decoder = cell_decoder.unsqueeze(0).repeat(self.num_layers, 1, 1)
        
        return outputs, hidden_decoder, cell_decoder


class BahdanauAttention(nn.Module):
    """Bahdanau (Additive) Attention Mechanism"""
    
    def __init__(self, encoder_hidden_dim, decoder_hidden_dim):
        """
        Initialize attention mechanism.
        
        Args:
            encoder_hidden_dim: Hidden dimension of encoder (bidirectional, so hidden_dim*2)
            decoder_hidden_dim: Hidden dimension of decoder
        """
        super(BahdanauAttention, self).__init__()
        
        self.encoder_hidden_dim = encoder_hidden_dim
        self.decoder_hidden_dim = decoder_hidden_dim
        
        # Attention projections
        self.W_encoder = nn.Linear(encoder_hidden_dim, decoder_hidden_dim, bias=False)
        self.W_decoder = nn.Linear(decoder_hidden_dim, decoder_hidden_dim, bias=False)
        self.v = nn.Linear(decoder_hidden_dim, 1, bias=False)
    
    def forward(self, decoder_hidden, encoder_outputs, mask=None):
        """
        Compute attention weights and context vector.
        
        Args:
            decoder_hidden: Decoder hidden state [batch_size, decoder_hidden_dim]
            encoder_outputs: Encoder outputs [batch_size, src_len, encoder_hidden_dim]
            mask: Mask for padding [batch_size, src_len]
        
        Returns:
            context: Context vector [batch_size, encoder_hidden_dim]
            attention_weights: Attention weights [batch_size, src_len]
        """
        batch_size = encoder_outputs.size(0)
        src_len = encoder_outputs.size(1)
        
        # Project encoder outputs
        encoder_proj = self.W_encoder(encoder_outputs)  # [batch, src_len, dec_hidden]
        
        # Project decoder hidden
        decoder_proj = self.W_decoder(decoder_hidden).unsqueeze(1)  # [batch, 1, dec_hidden]
        
        # Compute attention scores
        # energy = tanh(W_e * encoder + W_d * decoder)
        energy = torch.tanh(encoder_proj + decoder_proj)  # [batch, src_len, dec_hidden]
        
        # Compute attention weights
        attention_scores = self.v(energy).squeeze(2)  # [batch, src_len]
        
        # Apply mask if provided
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e10)
        
        # Normalize with softmax
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch, src_len]
        
        # Compute context vector
        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)  # [batch, encoder_hidden_dim]
        
        return context, attention_weights


class AttentionDecoder(nn.Module):
    """LSTM Decoder with Attention"""
    
    def __init__(self, output_size, embedding_dim, encoder_hidden_dim, 
                 decoder_hidden_dim, num_layers=1, dropout=0.3):
        """
        Initialize attention decoder.
        
        Args:
            output_size: Size of target vocabulary
            embedding_dim: Dimension of embeddings
            encoder_hidden_dim: Hidden dimension of encoder (bidirectional)
            decoder_hidden_dim: Hidden dimension of decoder
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(AttentionDecoder, self).__init__()
        
        self.output_size = output_size
        self.decoder_hidden_dim = decoder_hidden_dim
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(output_size, embedding_dim, padding_idx=0)
        
        # LSTM input: embedding + context vector
        self.lstm = nn.LSTM(
            embedding_dim + encoder_hidden_dim,
            decoder_hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention mechanism
        self.attention = BahdanauAttention(encoder_hidden_dim, decoder_hidden_dim)
        
        # Output projection: decoder_output + context + embedding
        self.fc_out = nn.Linear(
            decoder_hidden_dim + encoder_hidden_dim + embedding_dim,
            output_size
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_token, hidden, cell, encoder_outputs, mask=None):
        """
        Forward pass for one time step.
        
        Args:
            input_token: Input token [batch_size, 1]
            hidden: Hidden state [num_layers, batch_size, decoder_hidden_dim]
            cell: Cell state [num_layers, batch_size, decoder_hidden_dim]
            encoder_outputs: Encoder outputs [batch_size, src_len, encoder_hidden_dim]
            mask: Mask for padding [batch_size, src_len]
        
        Returns:
            output: Output logits [batch_size, output_size]
            hidden: Updated hidden state
            cell: Updated cell state
            attention_weights: Attention weights [batch_size, src_len]
        """
        # Embed input
        embedded = self.dropout(self.embedding(input_token))  # [batch, 1, emb_dim]
        
        # Compute attention using last layer's hidden state
        decoder_hidden_for_attn = hidden[-1]  # [batch, decoder_hidden]
        context, attention_weights = self.attention(decoder_hidden_for_attn, encoder_outputs, mask)
        
        # Concatenate embedding and context
        context = context.unsqueeze(1)  # [batch, 1, encoder_hidden]
        lstm_input = torch.cat([embedded, context], dim=2)  # [batch, 1, emb+enc_hidden]
        
        # LSTM forward
        lstm_output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        # lstm_output: [batch, 1, decoder_hidden]
        
        # Concatenate lstm_output, context, and embedded for prediction
        lstm_output = lstm_output.squeeze(1)  # [batch, decoder_hidden]
        context = context.squeeze(1)  # [batch, encoder_hidden]
        embedded = embedded.squeeze(1)  # [batch, emb]
        
        prediction_input = torch.cat([lstm_output, context, embedded], dim=1)
        prediction = self.fc_out(prediction_input)  # [batch, output_size]
        
        return prediction, hidden, cell, attention_weights


class LSTMAttentionSeq2Seq(nn.Module):
    """LSTM Seq2Seq with Attention"""
    
    def __init__(self, encoder, decoder, device, pad_idx):
        """
        Initialize Seq2Seq model with attention.
        
        Args:
            encoder: Encoder module
            decoder: Decoder module  
            device: Device to run on
            pad_idx: Padding index for creating mask
        """
        super(LSTMAttentionSeq2Seq, self).__init__()
        
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.pad_idx = pad_idx
    
    def create_mask(self, src):
        """Create mask for padding tokens"""
        mask = (src != self.pad_idx).float()  # [batch, src_len]
        return mask
    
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
            attentions: Attention weights [batch_size, tgt_len, src_len]
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        src_len = src.size(1)
        tgt_vocab_size = self.decoder.output_size
        
        # Tensor to store decoder outputs and attention weights
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)
        attentions = torch.zeros(batch_size, tgt_len, src_len).to(self.device)
        
        # Create mask
        mask = self.create_mask(src)
        
        # Encode source
        encoder_outputs, hidden, cell = self.encoder(src, src_lengths)
        
        # First input to decoder is SOS token
        input_token = tgt[:, 0].unsqueeze(1)  # [batch, 1]
        
        # Decode
        for t in range(1, tgt_len):
            output, hidden, cell, attention_weights = self.decoder(
                input_token, hidden, cell, encoder_outputs, mask
            )
            outputs[:, t, :] = output
            attentions[:, t, :] = attention_weights
            
            # Teacher forcing
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1).unsqueeze(1)
            input_token = tgt[:, t].unsqueeze(1) if teacher_force else top1
        
        return outputs, attentions
    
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
            attentions: Attention weights [batch_size, max_length, src_len]
        """
        batch_size = src.size(0)
        src_len = src.size(1)
        
        # Create mask
        mask = self.create_mask(src)
        
        # Encode
        encoder_outputs, hidden, cell = self.encoder(src, src_lengths)
        
        # Start with SOS
        input_token = torch.full((batch_size, 1), sos_idx, dtype=torch.long).to(self.device)
        
        generated = []
        attentions = torch.zeros(batch_size, max_length, src_len).to(self.device)
        
        for t in range(max_length):
            output, hidden, cell, attention_weights = self.decoder(
                input_token, hidden, cell, encoder_outputs, mask
            )
            top1 = output.argmax(1).unsqueeze(1)
            generated.append(top1)
            attentions[:, t, :] = attention_weights
            input_token = top1
        
        generated = torch.cat(generated, dim=1)  # [batch, max_len]
        
        return generated, attentions
