#!/usr/bin/env python3
"""
Evaluation script for all trained models
"""

import torch
import os
import sys
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from src.models import (
    RNNEncoder, RNNDecoder, VanillaRNNSeq2Seq,
    LSTMEncoder, LSTMDecoder, LSTMSeq2Seq,
    BiLSTMEncoder, AttentionDecoder, LSTMAttentionSeq2Seq
)
from src.utils import (
    evaluate_model, print_metrics, load_checkpoint,
    plot_metrics_comparison, plot_training_curves
)


def load_data_and_vocab():
    """Load preprocessed data and vocabularies"""
    print("Loading vocabularies and data...")
    
    # Load vocabularies
    vocab_path = os.path.join(Config.CHECKPOINT_DIR, 'vocabularies.pth')
    vocab_data = torch.load(vocab_path, weights_only=False)
    src_vocab = vocab_data['src_vocab']
    tgt_vocab = vocab_data['tgt_vocab']
    
    print(f"✓ Loaded vocabularies")
    print(f"  Source vocab size: {len(src_vocab)}")
    print(f"  Target vocab size: {len(tgt_vocab)}")
    
    # We need to reload the data to create test loader
    from src.data import load_and_preprocess_data, create_dataloaders
    
    train_data, val_data, test_data, _, _ = load_and_preprocess_data(
        Config, src_vocab=src_vocab, tgt_vocab=tgt_vocab
    )
    _, _, test_loader = create_dataloaders(
        train_data, val_data, test_data, src_vocab, tgt_vocab, Config
    )
    
    return test_loader, src_vocab, tgt_vocab


def evaluate_vanilla_rnn(test_loader, src_vocab, tgt_vocab):
    """Evaluate Vanilla RNN model"""
    print("\n" + "="*60)
    print("Evaluating Vanilla RNN")
    print("="*60)
    
    # Initialize model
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
    
    model = VanillaRNNSeq2Seq(
        encoder=rnn_encoder,
        decoder=rnn_decoder,
        device=Config.DEVICE
    )
    
    # Load checkpoint
    checkpoint_path = os.path.join(Config.CHECKPOINT_DIR, 'vanilla_rnn_best.pth')
    model = load_checkpoint(model, checkpoint_path, Config.DEVICE)
    
    # Evaluate
    metrics, references, hypotheses = evaluate_model(
        model, test_loader, tgt_vocab, Config.DEVICE, model_type='vanilla'
    )
    
    print_metrics(metrics, 'Vanilla RNN Test')
    
    return metrics, references, hypotheses


def evaluate_lstm(test_loader, src_vocab, tgt_vocab):
    """Evaluate LSTM model"""
    print("\n" + "="*60)
    print("Evaluating LSTM")
    print("="*60)
    
    # Initialize model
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
    
    model = LSTMSeq2Seq(
        encoder=lstm_encoder,
        decoder=lstm_decoder,
        device=Config.DEVICE
    )
    
    # Load checkpoint
    checkpoint_path = os.path.join(Config.CHECKPOINT_DIR, 'lstm_best.pth')
    model = load_checkpoint(model, checkpoint_path, Config.DEVICE)
    
    # Evaluate
    metrics, references, hypotheses = evaluate_model(
        model, test_loader, tgt_vocab, Config.DEVICE, model_type='lstm'
    )
    
    print_metrics(metrics, 'LSTM Test')
    
    return metrics, references, hypotheses


def evaluate_lstm_attention(test_loader, src_vocab, tgt_vocab):
    """Evaluate LSTM with Attention model"""
    print("\n" + "="*60)
    print("Evaluating LSTM with Attention")
    print("="*60)
    
    # Initialize model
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
    
    # Evaluate
    metrics, references, hypotheses = evaluate_model(
        model, test_loader, tgt_vocab, Config.DEVICE, model_type='attention'
    )
    
    print_metrics(metrics, 'LSTM+Attention Test')
    
    return metrics, references, hypotheses


def main():
    """Main evaluation function"""
    
    print("\n" + "="*60)
    print("Evaluating All Models on Test Set")
    print("="*60)
    
    # Load data
    test_loader, src_vocab, tgt_vocab = load_data_and_vocab()
    
    # Evaluate all models
    results = {}
    
    # Vanilla RNN
    vanilla_metrics, _, _ = evaluate_vanilla_rnn(test_loader, src_vocab, tgt_vocab)
    results['Vanilla RNN'] = vanilla_metrics
    
    # LSTM
    lstm_metrics, _, _ = evaluate_lstm(test_loader, src_vocab, tgt_vocab)
    results['LSTM'] = lstm_metrics
    
    # LSTM with Attention
    attention_metrics, _, _ = evaluate_lstm_attention(test_loader, src_vocab, tgt_vocab)
    results['LSTM+Attention'] = attention_metrics
    
    # Save all results
    results_path = os.path.join(Config.RESULTS_DIR, 'test_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Saved results to {results_path}")
    
    # Print comparison
    print("\n" + "="*60)
    print("Model Comparison")
    print("="*60)
    print(f"{'Model':<20} {'BLEU':<10} {'Token Acc':<12} {'Exact Match':<12}")
    print("-"*60)
    for model_name, metrics in results.items():
        print(f"{model_name:<20} {metrics['bleu']:<10.4f} "
              f"{metrics['token_accuracy']:<12.4f} {metrics['exact_match']:<12.4f}")
    print("="*60)
    
    # Create comparison plot
    print("\nGenerating comparison plots...")
    plot_metrics_comparison(
        results, 
        save_path=os.path.join(Config.VIS_DIR, 'metrics_comparison.png')
    )
    
    # Load and plot training curves
    from src.utils import load_history
    
    histories = {}
    for model_name in ['vanilla_rnn', 'lstm', 'lstm_attention']:
        history_path = os.path.join(Config.RESULTS_DIR, f'{model_name}_history.json')
        if os.path.exists(history_path):
            histories[model_name] = load_history(history_path)
    
    if histories:
        plot_training_curves(
            {
                'Vanilla RNN': histories.get('vanilla_rnn', {}),
                'LSTM': histories.get('lstm', {}),
                'LSTM+Attention': histories.get('lstm_attention', {})
            },
            save_path=os.path.join(Config.VIS_DIR, 'training_curves.png')
        )
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    print(f"\nResults saved in: {Config.RESULTS_DIR}")
    print(f"Visualizations saved in: {Config.VIS_DIR}")
    print("\nNext step:")
    print("Run visualize.py to generate attention visualizations")


if __name__ == '__main__':
    main()
