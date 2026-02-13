#!/usr/bin/env python3
"""
Generate attention visualizations
"""

import torch
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from src.models import BiLSTMEncoder, AttentionDecoder, LSTMAttentionSeq2Seq
from src.utils import load_checkpoint, visualize_attention_examples


def main():
    """Main visualization function"""
    
    print("\n" + "="*60)
    print("Generating Attention Visualizations")
    print("="*60)
    
    # Load vocabularies
    vocab_path = os.path.join(Config.CHECKPOINT_DIR, 'vocabularies.pth')
    vocab_data = torch.load(vocab_path, weights_only=False)
    src_vocab = vocab_data['src_vocab']
    tgt_vocab = vocab_data['tgt_vocab']
    
    print(f"✓ Loaded vocabularies")
    
    # Load test data
    from src.data import load_and_preprocess_data, create_dataloaders
    
    print("\nLoading test data...")
    train_data, val_data, test_data, _, _ = load_and_preprocess_data(Config)
    _, _, test_loader = create_dataloaders(
        train_data, val_data, test_data, src_vocab, tgt_vocab, Config
    )
    
    # Initialize attention model
    print("\nInitializing LSTM+Attention model...")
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
        encoder_hidden_dim=Config.HIDDEN_DIM * 2,
        decoder_hidden_dim=Config.HIDDEN_DIM,
        num_layers=Config.NUM_LAYERS,
        dropout=Config.DROPOUT
    )
    
    model = LSTMAttentionSeq2Seq(
        encoder=attention_encoder,
        decoder=attention_decoder,
        device=Config.DEVICE,
        pad_idx=src_vocab.pad_idx
    )
    
    # Load checkpoint
    checkpoint_path = os.path.join(Config.CHECKPOINT_DIR, 'lstm_attention_best.pth')
    model = load_checkpoint(model, checkpoint_path, Config.DEVICE)
    
    # Generate visualizations
    print("\nGenerating attention heatmaps...")
    save_dir = os.path.join(Config.VIS_DIR, 'attention_heatmaps')
    
    visualize_attention_examples(
        model=model,
        data_loader=test_loader,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        device=Config.DEVICE,
        save_dir=save_dir,
        num_examples=5  # Generate 5 examples as required
    )
    
    print("\n" + "="*60)
    print("Attention Visualization Complete!")
    print("="*60)
    print(f"\nVisualizations saved in: {save_dir}")
    print("\nGenerated files:")
    print("  - attention_example_1.png (and .txt)")
    print("  - attention_example_2.png (and .txt)")
    print("  - attention_example_3.png (and .txt)")
    print("  - attention_example_4.png (and .txt)")
    print("  - attention_example_5.png (and .txt)")
    print("\nEach .txt file contains:")
    print("  - Source docstring")
    print("  - Ground truth code")
    print("  - Generated code")


if __name__ == '__main__':
    main()
