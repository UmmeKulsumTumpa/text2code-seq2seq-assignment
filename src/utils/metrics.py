"""
Evaluation metrics for code generation
"""

import torch
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from collections import Counter


# Download NLTK data if not already present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


def calculate_bleu(reference, hypothesis, max_n=4):
    """
    Calculate BLEU score for a single reference-hypothesis pair.
    
    Args:
        reference: Reference sentence (string or list of tokens)
        hypothesis: Hypothesis sentence (string or list of tokens)
        max_n: Maximum n-gram to consider
    
    Returns:
        BLEU score (float)
    """
    if isinstance(reference, str):
        reference = reference.split()
    if isinstance(hypothesis, str):
        hypothesis = hypothesis.split()
    
    # Handle empty cases
    if len(hypothesis) == 0:
        return 0.0
    
    # Use smoothing function to handle zero counts
    smoothing = SmoothingFunction().method1
    
    # Calculate BLEU with equal weights for n-grams up to max_n
    weights = tuple([1.0/max_n] * max_n)
    
    try:
        score = sentence_bleu([reference], hypothesis, weights=weights, 
                             smoothing_function=smoothing)
    except:
        score = 0.0
    
    return score


def calculate_token_accuracy(references, hypotheses):
    """
    Calculate token-level accuracy.
    
    Args:
        references: List of reference sentences
        hypotheses: List of hypothesis sentences
    
    Returns:
        Token accuracy (float)
    """
    total_tokens = 0
    correct_tokens = 0
    
    for ref, hyp in zip(references, hypotheses):
        if isinstance(ref, str):
            ref = ref.split()
        if isinstance(hyp, str):
            hyp = hyp.split()
        
        # Align based on minimum length
        min_len = min(len(ref), len(hyp))
        
        for i in range(min_len):
            if ref[i] == hyp[i]:
                correct_tokens += 1
            total_tokens += 1
        
        # Add remaining tokens as incorrect
        total_tokens += abs(len(ref) - len(hyp))
    
    if total_tokens == 0:
        return 0.0
    
    return correct_tokens / total_tokens


def calculate_exact_match(references, hypotheses):
    """
    Calculate exact match accuracy.
    
    Args:
        references: List of reference sentences
        hypotheses: List of hypothesis sentences
    
    Returns:
        Exact match accuracy (float)
    """
    if len(references) == 0:
        return 0.0
    
    matches = 0
    for ref, hyp in zip(references, hypotheses):
        if isinstance(ref, str):
            ref = ref.strip()
        else:
            ref = ' '.join(ref).strip()
        
        if isinstance(hyp, str):
            hyp = hyp.strip()
        else:
            hyp = ' '.join(hyp).strip()
        
        if ref == hyp:
            matches += 1
    
    return matches / len(references)


def evaluate_model(model, data_loader, tgt_vocab, device, model_type='vanilla'):
    """
    Evaluate model on a dataset.
    
    Args:
        model: Trained model
        data_loader: DataLoader for evaluation
        tgt_vocab: Target vocabulary
        device: Device to run on
        model_type: Type of model ('vanilla', 'lstm', 'attention')
    
    Returns:
        Dictionary of metrics
    """
    model.eval()
    
    all_references = []
    all_hypotheses = []
    bleu_scores = []
    
    with torch.no_grad():
        for batch in data_loader:
            src = batch['src'].to(device)
            src_lengths = batch['src_lengths'].to(device)
            tgt = batch['tgt'].to(device)
            
            # Generate predictions
            if model_type == 'attention':
                predictions, _ = model.generate(
                    src, src_lengths,
                    max_length=tgt.size(1),
                    sos_idx=tgt_vocab.sos_idx,
                    eos_idx=tgt_vocab.eos_idx
                )
            else:
                predictions = model.generate(
                    src, src_lengths,
                    max_length=tgt.size(1),
                    sos_idx=tgt_vocab.sos_idx,
                    eos_idx=tgt_vocab.eos_idx
                )
            
            # Decode predictions and references
            for i in range(predictions.size(0)):
                pred_seq = predictions[i].cpu().tolist()
                ref_seq = tgt[i].cpu().tolist()
                
                # Decode
                pred_text = tgt_vocab.decode(pred_seq, skip_special=True)
                ref_text = tgt_vocab.decode(ref_seq, skip_special=True)
                
                all_references.append(ref_text)
                all_hypotheses.append(pred_text)
                
                # Calculate BLEU for this example
                bleu = calculate_bleu(ref_text, pred_text)
                bleu_scores.append(bleu)
    
    # Calculate metrics
    avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0
    token_acc = calculate_token_accuracy(all_references, all_hypotheses)
    exact_match = calculate_exact_match(all_references, all_hypotheses)
    
    metrics = {
        'bleu': avg_bleu,
        'token_accuracy': token_acc,
        'exact_match': exact_match,
        'num_samples': len(all_references)
    }
    
    return metrics, all_references, all_hypotheses


def print_metrics(metrics, split_name='Test'):
    """Print metrics in a formatted way"""
    print(f"\n{split_name} Metrics:")
    print("=" * 50)
    print(f"BLEU Score:        {metrics['bleu']:.4f}")
    print(f"Token Accuracy:    {metrics['token_accuracy']:.4f}")
    print(f"Exact Match:       {metrics['exact_match']:.4f}")
    print(f"Number of Samples: {metrics['num_samples']}")
    print("=" * 50)


def analyze_by_length(references, hypotheses, bleu_scores):
    """
    Analyze performance by input length.
    
    Args:
        references: List of reference texts
        hypotheses: List of hypothesis texts  
        bleu_scores: List of BLEU scores
    
    Returns:
        Dictionary with length bins and their average BLEU scores
    """
    length_bins = {
        'short (1-10)': [],
        'medium (11-30)': [],
        'long (31+)': []
    }
    
    for ref, hyp, bleu in zip(references, hypotheses, bleu_scores):
        ref_len = len(ref.split())
        
        if ref_len <= 10:
            length_bins['short (1-10)'].append(bleu)
        elif ref_len <= 30:
            length_bins['medium (11-30)'].append(bleu)
        else:
            length_bins['long (31+)'].append(bleu)
    
    # Calculate averages
    results = {}
    for bin_name, scores in length_bins.items():
        if scores:
            results[bin_name] = {
                'avg_bleu': sum(scores) / len(scores),
                'count': len(scores)
            }
        else:
            results[bin_name] = {
                'avg_bleu': 0.0,
                'count': 0
            }
    
    return results
