#!/usr/bin/env python3
"""
Advanced evaluation with Beam Search and Syntax Validation (Bonus Features)
Run this after evaluate.py to compare greedy vs beam search decoding
"""

import torch
import os
import sys
import json
import argparse

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from src.models import (
    RNNEncoder, RNNDecoder, VanillaRNNSeq2Seq,
    LSTMEncoder, LSTMDecoder, LSTMSeq2Seq,
    BiLSTMEncoder, AttentionDecoder, LSTMAttentionSeq2Seq
)
from src.utils import load_checkpoint
from src.utils.train_utils import beam_search_decode
from src.utils.metrics import calculate_bleu, calculate_token_accuracy, calculate_exact_match
from src.utils.syntax_validator import (
    validate_generated_codes, print_syntax_validation_report, analyze_common_errors
)
from src.data import load_and_preprocess_data, create_dataloaders
from tqdm import tqdm


def evaluate_model_beam_search(model, test_loader, tgt_vocab, device, beam_size=5, 
                               model_type='vanilla', length_penalty=0.7, temperature=0.8):
    """
    Evaluate model using beam search decoding.
    
    Args:
        model: Trained model
        test_loader: Test data loader
        tgt_vocab: Target vocabulary
        device: Device to run on
        beam_size: Beam width for beam search
        model_type: 'vanilla', 'lstm', or 'attention'
    
    Returns:
        Dictionary with metrics and predictions
    """
    model.eval()
    
    all_predictions = []
    all_references = []
    all_pred_strs = []
    all_ref_strs = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Beam Search Evaluation'):
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            src_lengths = batch['src_lengths'].to(device)
            
            # Beam search decode
            predictions = beam_search_decode(
                model, src, src_lengths, tgt_vocab, device,
                beam_size=beam_size, max_len=Config.MAX_CODE_LENGTH,
                model_type=model_type, length_penalty_alpha=length_penalty,
                temperature=temperature
            )
            
            all_predictions.append(predictions)
            all_references.append(tgt)
            
            # Convert to strings for BLEU and syntax validation
            for pred, ref in zip(predictions, tgt):
                pred_tokens = []
                for idx in pred:
                    idx_val = idx.item()
                    if idx_val not in [tgt_vocab.pad_idx, tgt_vocab.sos_idx, tgt_vocab.eos_idx]:
                        # Safety check for valid index
                        if idx_val in tgt_vocab.idx2token:
                            pred_tokens.append(tgt_vocab.idx2token[idx_val])
                
                ref_tokens = []
                for idx in ref:
                    idx_val = idx.item()
                    if idx_val not in [tgt_vocab.pad_idx, tgt_vocab.sos_idx, tgt_vocab.eos_idx]:
                        # Safety check for valid index
                        if idx_val in tgt_vocab.idx2token:
                            ref_tokens.append(tgt_vocab.idx2token[idx_val])
                
                pred_str = ' '.join(pred_tokens) if pred_tokens else ''
                ref_str = ' '.join(ref_tokens) if ref_tokens else ''
                
                all_pred_strs.append(pred_str)
                all_ref_strs.append(ref_str)
    
    # Note: No need to concatenate tensors since we use string representations for metrics
    # all_predictions and all_references have variable lengths, making concatenation problematic
    
    # Calculate metrics
    # Calculate BLEU for each pair and average
    bleu_scores = []
    for pred_str, ref_str in zip(all_pred_strs, all_ref_strs):
        bleu = calculate_bleu(ref_str, pred_str)
        bleu_scores.append(bleu)
    bleu_val = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0
    
    token_acc = calculate_token_accuracy(all_ref_strs, all_pred_strs)
    exact_match = calculate_exact_match(all_ref_strs, all_pred_strs)
    
    # Syntax validation (Bonus)
    syntax_stats = validate_generated_codes(all_pred_strs, all_ref_strs)
    error_analysis = analyze_common_errors(all_pred_strs)
    
    return {
        'bleu': bleu_val,
        'token_accuracy': token_acc,
        'exact_match': exact_match,
        'syntax_accuracy': syntax_stats['syntax_accuracy'],
        'num_samples': len(all_pred_strs),
        'syntax_stats': syntax_stats,
        'error_analysis': error_analysis,
        'predictions': all_pred_strs[:10],  # Save first 10 for inspection
        'references': all_ref_strs[:10]
    }


def main():
    parser = argparse.ArgumentParser(description='Advanced Evaluation with Beam Search')
    parser.add_argument('--beam-size', type=int, default=5, help='Beam search width')
    parser.add_argument('--length-penalty', type=float, default=0.7, 
                       help='Length penalty alpha (0.6-1.0, higher penalizes short sequences)')
    parser.add_argument('--temperature', type=float, default=0.8,
                       help='Softmax temperature (0.5-1.0, lower = more confident)')
    parser.add_argument('--models', nargs='+', default=['vanilla_rnn', 'lstm', 'lstm_attention'],
                       help='Models to evaluate')
    args = parser.parse_args()
    
    print("="*60)
    print("ADVANCED EVALUATION - BEAM SEARCH + SYNTAX VALIDATION")
    print("="*60)
    print(f"Beam Size: {args.beam_size}")
    print(f"Length Penalty: {args.length_penalty}")
    print(f"Temperature: {args.temperature}")
    print("="*60)
    
    # Load vocabularies
    vocab_path = os.path.join(Config.CHECKPOINT_DIR, 'vocabularies.pth')
    vocab_data = torch.load(vocab_path, weights_only=False)
    src_vocab = vocab_data['src_vocab']
    tgt_vocab = vocab_data['tgt_vocab']
    
    # Load data
    print("\nLoading test data...")
    train_data, val_data, test_data, _, _ = load_and_preprocess_data(
        Config, src_vocab=src_vocab, tgt_vocab=tgt_vocab
    )
    
    # Create dataloaders
    _, _, test_loader = create_dataloaders(
        train_data, val_data, test_data, src_vocab, tgt_vocab, Config
    )
    
    device = Config.DEVICE
    results = {}
    
    # Evaluate each model
    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"Evaluating {model_name.upper()} with Beam Search")
        print(f"{'='*60}")
        
        # Load model
        if model_name == 'vanilla_rnn':
            encoder = RNNEncoder(len(src_vocab), Config.EMBEDDING_DIM, Config.HIDDEN_DIM,
                               Config.NUM_LAYERS, Config.DROPOUT)
            decoder = RNNDecoder(len(tgt_vocab), Config.EMBEDDING_DIM, Config.HIDDEN_DIM,
                               Config.NUM_LAYERS, Config.DROPOUT)
            model = VanillaRNNSeq2Seq(encoder, decoder, device)
            model_type = 'vanilla'
            
        elif model_name == 'lstm':
            encoder = LSTMEncoder(len(src_vocab), Config.EMBEDDING_DIM, Config.HIDDEN_DIM,
                                Config.NUM_LAYERS, Config.DROPOUT)
            decoder = LSTMDecoder(len(tgt_vocab), Config.EMBEDDING_DIM, Config.HIDDEN_DIM,
                                Config.NUM_LAYERS, Config.DROPOUT)
            model = LSTMSeq2Seq(encoder, decoder, device)
            model_type = 'lstm'
            
        else:  # lstm_attention
            encoder = BiLSTMEncoder(len(src_vocab), Config.EMBEDDING_DIM, Config.HIDDEN_DIM,
                                  Config.NUM_LAYERS, Config.DROPOUT)
            decoder = AttentionDecoder(len(tgt_vocab), Config.EMBEDDING_DIM, Config.HIDDEN_DIM,
                                     Config.NUM_LAYERS, Config.DROPOUT)
            model = LSTMAttentionSeq2Seq(encoder, decoder, device)
            model_type = 'attention'
        
        # Load checkpoint
        checkpoint_path = os.path.join(Config.CHECKPOINT_DIR, f'{model_name}_best.pth')
        model = load_checkpoint(model, checkpoint_path, device)
        
        # Evaluate with beam search
        metrics = evaluate_model_beam_search(
            model, test_loader, tgt_vocab, device,
            beam_size=args.beam_size, model_type=model_type,
            length_penalty=args.length_penalty, temperature=args.temperature
        )
        
        results[model_name] = metrics
        
        # Print results
        print(f"\n{model_name.upper()} Beam Search Results:")
        print("="*50)
        print(f"BLEU Score:        {metrics['bleu']:.4f}")
        print(f"Token Accuracy:    {metrics['token_accuracy']:.4f}")
        print(f"Exact Match:       {metrics['exact_match']:.4f}")
        print(f"Syntax Accuracy:   {metrics['syntax_accuracy']:.4f}")
        print(f"Number of Samples: {metrics['num_samples']}")
        print("="*50)
        
        # Print syntax validation report
        print_syntax_validation_report(metrics['syntax_stats'])
        
        # Print error analysis
        if metrics['error_analysis']['total_errors'] > 0:
            print("\nCommon Syntax Errors:")
            print("-"*50)
            for error, count in metrics['error_analysis']['most_common']:
                print(f"  {error}: {count} occurrences")
    
    # Save results
    output_path = os.path.join(Config.RESULTS_DIR, 'beam_search_results.json')
    with open(output_path, 'w') as f:
        # Convert to serializable format
        save_results = {}
        for model, metrics in results.items():
            save_results[model] = {
                'bleu': float(metrics['bleu']),
                'token_accuracy': float(metrics['token_accuracy']),
                'exact_match': float(metrics['exact_match']),
                'syntax_accuracy': float(metrics['syntax_accuracy']),
                'num_samples': metrics['num_samples'],
                'valid_syntax_count': metrics['syntax_stats']['valid_predictions'],
                'invalid_syntax_count': metrics['syntax_stats']['invalid_predictions']
            }
        json.dump(save_results, f, indent=2)
    
    print(f"\n✓ Saved beam search results to {output_path}")
    
    # Comparison with greedy decoding
    print("\n" + "="*60)
    print("COMPARISON: Greedy vs Beam Search")
    print("="*60)
    
    # Load greedy results if they exist
    greedy_path = os.path.join(Config.RESULTS_DIR, 'test_results.json')
    if os.path.exists(greedy_path):
        with open(greedy_path, 'r') as f:
            greedy_results = json.load(f)
        
        print(f"\n{'Model':<20} {'Greedy BLEU':<15} {'Beam BLEU':<15} {'Improvement'}")
        print("-"*60)
        
        for model in args.models:
            greedy_bleu = greedy_results.get(model, {}).get('bleu', 0)
            beam_bleu = results[model]['bleu']
            improvement = ((beam_bleu - greedy_bleu) / greedy_bleu * 100) if greedy_bleu > 0 else 0
            
            print(f"{model:<20} {greedy_bleu:<15.4f} {beam_bleu:<15.4f} +{improvement:.1f}%")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)


if __name__ == '__main__':
    main()
