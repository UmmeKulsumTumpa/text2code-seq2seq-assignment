#!/usr/bin/env python3
"""
Main training script for all three seq2seq models
"""

import torch
import random
import numpy as np
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from src.data import load_and_preprocess_data, create_dataloaders
from src.models import (
    RNNEncoder, RNNDecoder, VanillaRNNSeq2Seq,
    LSTMEncoder, LSTMDecoder, LSTMSeq2Seq,
    BiLSTMEncoder, AttentionDecoder, LSTMAttentionSeq2Seq
)
from src.utils import train_model, save_history


def set_seed(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_training_progress():
    """Load training progress tracker"""
    progress_file = os.path.join(Config.CHECKPOINT_DIR, 'training_progress.json')
    if os.path.exists(progress_file):
        import json
        with open(progress_file, 'r') as f:
            return json.load(f)
    return {'completed_models': [], 'data_prepared': False}


def save_training_progress(progress):
    """Save training progress tracker"""
    import json
    progress_file = os.path.join(Config.CHECKPOINT_DIR, 'training_progress.json')
    with open(progress_file, 'w') as f:
        json.dump(progress, f, indent=2)


def main():
    """Main training function with resumption support"""
    
    # Set seed
    set_seed(Config.SEED)
    
    # Display configuration
    Config.display()
    
    print(f"\nDevice: {Config.DEVICE}")
    print(f"PyTorch Version: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    
    # Create directories
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    os.makedirs(Config.VIS_DIR, exist_ok=True)
    
    # Load progress tracker
    progress = load_training_progress()
    print(f"\n📊 Progress Tracker Loaded")
    print(f"   Completed models: {progress['completed_models'] if progress['completed_models'] else 'None'}")
    print(f"   Data prepared: {progress['data_prepared']}")
    
    print("\n" + "="*60)
    print("STEP 1: Loading and Preprocessing Data")
    print("="*60)
    
    # Check if data is already prepared
    vocab_path = os.path.join(Config.CHECKPOINT_DIR, 'vocabularies.pth')
    if progress['data_prepared'] and os.path.exists(vocab_path):
        print("\n✅ Data already prepared, loading vocabularies...")
        vocab_data = torch.load(vocab_path, weights_only=False)
        src_vocab = vocab_data['src_vocab']
        tgt_vocab = vocab_data['tgt_vocab']
        
        # Still need to create dataloaders
        train_data, val_data, test_data, _, _ = load_and_preprocess_data(Config, 
                                                                          src_vocab=src_vocab, 
                                                                          tgt_vocab=tgt_vocab)
        train_loader, val_loader, test_loader = create_dataloaders(
            train_data, val_data, test_data, src_vocab, tgt_vocab, Config
        )
        print("✓ Loaded existing vocabularies and recreated dataloaders")
    else:
        # Load data
        train_data, val_data, test_data, src_vocab, tgt_vocab = load_and_preprocess_data(Config)
        
        # Create dataloaders
        train_loader, val_loader, test_loader = create_dataloaders(
            train_data, val_data, test_data, src_vocab, tgt_vocab, Config
        )
        
        # Save vocabularies
        torch.save({
            'src_vocab': src_vocab,
            'tgt_vocab': tgt_vocab
        }, vocab_path)
        print("\n✓ Saved vocabularies")
        
        # Mark data as prepared
        progress['data_prepared'] = True
        save_training_progress(progress)
    
    # Dictionary to store all histories
    all_histories = {}
    
    # ========================================
    # Model 1: Vanilla RNN
    # ========================================
    if 'vanilla_rnn' in progress['completed_models']:
        print("\n" + "="*60)
        print("⏭️  Vanilla RNN already trained, skipping...")
        print("="*60)
        vanilla_history = None
    else:
        print("\n" + "="*60)
        print("STEP 2: Training Vanilla RNN Seq2Seq")
        print("="*60)
        
        rnn_encoder = RNNEncoder(
            input_size=len(src_vocab),
            embedding_dim=Config.EMBEDDING_DIM,
            hidden_dim=Config.HIDDEN_DIM,
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        )
        
        rnn_decoder = RNNDecoder(
            output_size=len(tgt_vocab),
            embedding_dim=Config.EMBEDDING_DIM,
            hidden_dim=Config.HIDDEN_DIM,
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        )
        
        vanilla_rnn_model = VanillaRNNSeq2Seq(
            encoder=rnn_encoder,
            decoder=rnn_decoder,
            device=Config.DEVICE
        )
        
        print(f"Vanilla RNN Parameters: {sum(p.numel() for p in vanilla_rnn_model.parameters()):,}")
        
        vanilla_history = train_model(
            model=vanilla_rnn_model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=Config,
            model_name='vanilla_rnn',
            model_type='vanilla',
            resume=True
        )
        
        if vanilla_history:
            save_history(vanilla_history, os.path.join(Config.RESULTS_DIR, 'vanilla_rnn_history.json'))
            
            # Mark as completed
            if 'vanilla_rnn' not in progress['completed_models']:
                progress['completed_models'].append('vanilla_rnn')
                save_training_progress(progress)
        
        # Clean up
        del vanilla_rnn_model, rnn_encoder, rnn_decoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # ========================================
    # Model 2: LSTM
    # ========================================
    if 'lstm' in progress['completed_models']:
        print("\n" + "="*60)
        print("⏭️  LSTM already trained, skipping...")
        print("="*60)
        lstm_history = None
    else:
        print("\n" + "="*60)
        print("STEP 3: Training LSTM Seq2Seq")
        print("="*60)
        
        lstm_encoder = LSTMEncoder(
            input_size=len(src_vocab),
            embedding_dim=Config.EMBEDDING_DIM,
            hidden_dim=Config.HIDDEN_DIM,
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        )
        
        lstm_decoder = LSTMDecoder(
            output_size=len(tgt_vocab),
            embedding_dim=Config.EMBEDDING_DIM,
            hidden_dim=Config.HIDDEN_DIM,
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        )
        
        lstm_model = LSTMSeq2Seq(
            encoder=lstm_encoder,
            decoder=lstm_decoder,
            device=Config.DEVICE
        )
        
        print(f"LSTM Parameters: {sum(p.numel() for p in lstm_model.parameters()):,}")
        
        lstm_history = train_model(
            model=lstm_model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=Config,
            model_name='lstm',
            model_type='lstm',
            resume=True
        )
        
        if lstm_history:
            save_history(lstm_history, os.path.join(Config.RESULTS_DIR, 'lstm_history.json'))
            
            # Mark as completed
            if 'lstm' not in progress['completed_models']:
                progress['completed_models'].append('lstm')
                save_training_progress(progress)
        
        # Clean up
        del lstm_model, lstm_encoder, lstm_decoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # ========================================
    # Model 3: LSTM with Attention
    # ========================================
    if 'lstm_attention' in progress['completed_models']:
        print("\n" + "="*60)
        print("⏭️  LSTM+Attention already trained, skipping...")
        print("="*60)
        attention_history = None
    else:
        print("\n" + "="*60)
        print("STEP 4: Training LSTM with Attention")
        print("="*60)
        
        attention_encoder = BiLSTMEncoder(
            input_size=len(src_vocab),
            embedding_dim=Config.EMBEDDING_DIM,
            hidden_dim=Config.HIDDEN_DIM,
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        )
        
        attention_decoder = AttentionDecoder(
            output_size=len(tgt_vocab),
            embedding_dim=Config.EMBEDDING_DIM,
            encoder_hidden_dim=Config.HIDDEN_DIM * 2,  # Bidirectional
            decoder_hidden_dim=Config.HIDDEN_DIM,
            num_layers=Config.NUM_LAYERS,
            dropout=Config.DROPOUT
        )
        
        attention_model = LSTMAttentionSeq2Seq(
            encoder=attention_encoder,
            decoder=attention_decoder,
            device=Config.DEVICE,
            pad_idx=src_vocab.pad_idx
        )
        
        print(f"LSTM+Attention Parameters: {sum(p.numel() for p in attention_model.parameters()):,}")
        
        attention_history = train_model(
            model=attention_model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=Config,
            model_name='lstm_attention',
            model_type='attention',
            resume=True
        )
        
        if attention_history:
            save_history(attention_history, os.path.join(Config.RESULTS_DIR, 'lstm_attention_history.json'))
            
            # Mark as completed
            if 'lstm_attention' not in progress['completed_models']:
                progress['completed_models'].append('lstm_attention')
                save_training_progress(progress)
        
        # Clean up
        del attention_model, attention_encoder, attention_decoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print("\nAll models trained successfully.")
    print(f"Checkpoints saved in: {Config.CHECKPOINT_DIR}")
    print(f"Results saved in: {Config.RESULTS_DIR}")
    print("\nNext steps:")
    print("1. Run evaluate.py to evaluate all models on test set")
    print("2. Run visualize.py to generate attention visualizations")
    

if __name__ == '__main__':
    main()
