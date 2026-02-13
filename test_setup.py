#!/usr/bin/env python3
"""
Quick test script to verify setup
Tests data loading with small sample
"""

import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from src.data import load_and_preprocess_data, create_dataloaders
from src.models import (
    RNNEncoder, RNNDecoder, VanillaRNNSeq2Seq
)

def test_data_loading():
    """Test data loading with small sample"""
    print("Testing data loading...")
    
    # Load small sample
    train_data, val_data, test_data, src_vocab, tgt_vocab = load_and_preprocess_data(
        Config, sample_size=100
    )
    
    assert len(train_data) > 0, "No training data loaded"
    assert len(val_data) > 0, "No validation data loaded"
    assert len(test_data) > 0, "No test data loaded"
    assert len(src_vocab) > 10, "Source vocabulary too small"
    assert len(tgt_vocab) > 10, "Target vocabulary too small"
    
    print("✓ Data loading successful")
    print(f"  Train: {len(train_data)} samples")
    print(f"  Val: {len(val_data)} samples")
    print(f"  Test: {len(test_data)} samples")
    print(f"  Source vocab: {len(src_vocab)} tokens")
    print(f"  Target vocab: {len(tgt_vocab)} tokens")
    
    return train_data, val_data, test_data, src_vocab, tgt_vocab


def test_dataloader(train_data, val_data, test_data, src_vocab, tgt_vocab):
    """Test dataloader creation"""
    print("\nTesting dataloaders...")
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_data, val_data, test_data, src_vocab, tgt_vocab, Config
    )
    
    # Get one batch
    batch = next(iter(train_loader))
    
    assert 'src' in batch, "Source not in batch"
    assert 'tgt' in batch, "Target not in batch"
    assert batch['src'].shape[0] > 0, "Empty batch"
    
    print("✓ Dataloaders working")
    print(f"  Batch size: {batch['src'].shape[0]}")
    print(f"  Source shape: {batch['src'].shape}")
    print(f"  Target shape: {batch['tgt'].shape}")
    
    return train_loader, val_loader, test_loader


def test_model(src_vocab, tgt_vocab, train_loader):
    """Test model initialization and forward pass"""
    print("\nTesting model...")
    
    # Create small model
    encoder = RNNEncoder(
        input_size=len(src_vocab),
        embedding_dim=64,
        hidden_dim=64,
        num_layers=1,
        dropout=0.0
    )
    
    decoder = RNNDecoder(
        output_size=len(tgt_vocab),
        embedding_dim=64,
        hidden_dim=64,
        num_layers=1,
        dropout=0.0
    )
    
    model = VanillaRNNSeq2Seq(encoder, decoder, Config.DEVICE)
    model = model.to(Config.DEVICE)
    
    print(f"✓ Model initialized")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch = next(iter(train_loader))
    src = batch['src'].to(Config.DEVICE)
    tgt = batch['tgt'].to(Config.DEVICE)
    src_lengths = batch['src_lengths'].to(Config.DEVICE)
    
    with torch.no_grad():
        output = model(src, src_lengths, tgt, teacher_forcing_ratio=0.5)
    
    assert output.shape[0] == src.shape[0], "Batch size mismatch"
    assert output.shape[1] == tgt.shape[1], "Sequence length mismatch"
    assert output.shape[2] == len(tgt_vocab), "Vocabulary size mismatch"
    
    print("✓ Forward pass successful")
    print(f"  Output shape: {output.shape}")
    
    # Test generation
    print("\nTesting generation...")
    with torch.no_grad():
        generated = model.generate(
            src[:2], src_lengths[:2], max_length=20,
            sos_idx=tgt_vocab.sos_idx, eos_idx=tgt_vocab.eos_idx
        )
    
    assert generated.shape[0] == 2, "Generation batch size mismatch"
    
    print("✓ Generation successful")
    print(f"  Generated shape: {generated.shape}")
    
    # Decode and display
    for i in range(2):
        src_text = src_vocab.decode(src[i].cpu().tolist(), skip_special=True)
        gen_text = tgt_vocab.decode(generated[i].cpu().tolist(), skip_special=True)
        print(f"\n  Example {i+1}:")
        print(f"    Input:  {src_text[:60]}...")
        print(f"    Output: {gen_text[:60]}...")


def main():
    """Run all tests"""
    print("="*60)
    print("Running Setup Tests")
    print("="*60)
    print(f"\nDevice: {Config.DEVICE}")
    print(f"PyTorch version: {torch.__version__}")
    
    try:
        # Test data loading
        train_data, val_data, test_data, src_vocab, tgt_vocab = test_data_loading()
        
        # Test dataloaders
        train_loader, val_loader, test_loader = test_dataloader(
            train_data, val_data, test_data, src_vocab, tgt_vocab
        )
        
        # Test model
        test_model(src_vocab, tgt_vocab, train_loader)
        
        print("\n" + "="*60)
        print("ALL TESTS PASSED! ✓")
        print("="*60)
        print("\nYour setup is working correctly!")
        print("You can now run: python train.py")
        
    except Exception as e:
        print("\n" + "="*60)
        print("TEST FAILED! ✗")
        print("="*60)
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
