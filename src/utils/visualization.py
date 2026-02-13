"""
Visualization utilities
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import os


def plot_attention(attention, src_tokens, tgt_tokens, save_path=None, title="Attention Heatmap"):
    """
    Plot attention heatmap.
    
    Args:
        attention: Attention weights [tgt_len, src_len]
        src_tokens: List of source tokens
        tgt_tokens: List of target tokens
        save_path: Path to save figure
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(
        attention,
        xticklabels=src_tokens,
        yticklabels=tgt_tokens,
        cmap='YlOrRd',
        ax=ax,
        cbar_kws={'label': 'Attention Weight'}
    )
    
    ax.set_xlabel('Source Tokens (Docstring)', fontsize=12)
    ax.set_ylabel('Generated Tokens (Code)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Rotate labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved attention plot to {save_path}")
    
    plt.close()


def visualize_attention_examples(model, data_loader, src_vocab, tgt_vocab, 
                                 device, save_dir, num_examples=5):
    """
    Generate and save attention visualizations for sample examples.
    
    Args:
        model: Trained attention model
        data_loader: DataLoader with examples
        src_vocab: Source vocabulary
        tgt_vocab: Target vocabulary
        device: Device to run on
        save_dir: Directory to save visualizations
        num_examples: Number of examples to visualize
    """
    model.eval()
    
    os.makedirs(save_dir, exist_ok=True)
    
    examples_visualized = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            if examples_visualized >= num_examples:
                break
            
            src = batch['src'].to(device)
            src_lengths = batch['src_lengths'].to(device)
            tgt = batch['tgt'].to(device)
            
            # Generate with attention
            predictions, attentions = model.generate(
                src, src_lengths,
                max_length=tgt.size(1),
                sos_idx=tgt_vocab.sos_idx,
                eos_idx=tgt_vocab.eos_idx
            )
            
            # Visualize each example in batch
            batch_size = src.size(0)
            for i in range(batch_size):
                if examples_visualized >= num_examples:
                    break
                
                # Get source and target sequences
                src_seq = src[i].cpu().tolist()
                pred_seq = predictions[i].cpu().tolist()
                tgt_seq = tgt[i].cpu().tolist()
                attn = attentions[i].cpu().numpy()  # [tgt_len, src_len]
                
                # Decode sequences
                src_text = src_vocab.decode(src_seq, skip_special=True)
                pred_text = tgt_vocab.decode(pred_seq, skip_special=True)
                tgt_text = tgt_vocab.decode(tgt_seq, skip_special=True)
                
                # Get tokens
                src_tokens = src_text.split()
                pred_tokens = pred_text.split()
                
                # Skip if empty
                if len(src_tokens) == 0 or len(pred_tokens) == 0:
                    continue
                
                # Trim attention to actual lengths
                attn_trimmed = attn[:len(pred_tokens), :len(src_tokens)]
                
                # Create title
                title = f"Attention Heatmap - Example {examples_visualized + 1}"
                
                # Save path
                save_path = os.path.join(save_dir, f'attention_example_{examples_visualized + 1}.png')
                
                # Plot
                plot_attention(attn_trimmed, src_tokens, pred_tokens, save_path, title)
                
                # Also save text info
                text_path = os.path.join(save_dir, f'attention_example_{examples_visualized + 1}.txt')
                with open(text_path, 'w') as f:
                    f.write(f"Example {examples_visualized + 1}\n")
                    f.write("="*60 + "\n\n")
                    f.write(f"Source (Docstring):\n{src_text}\n\n")
                    f.write(f"Target (Ground Truth):\n{tgt_text}\n\n")
                    f.write(f"Predicted (Generated):\n{pred_text}\n\n")
                    f.write("="*60 + "\n")
                
                examples_visualized += 1
    
    print(f"\nGenerated {examples_visualized} attention visualizations in {save_dir}")


def plot_training_curves(history_dict, save_path=None):
    """
    Plot training and validation loss curves for all models.
    
    Args:
        history_dict: Dictionary mapping model names to history dicts
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for model_name, history in history_dict.items():
        epochs = history['epochs']
        train_loss = history['train_loss']
        val_loss = history['val_loss']
        
        ax.plot(epochs, train_loss, label=f'{model_name} - Train', linestyle='--', marker='o')
        ax.plot(epochs, val_loss, label=f'{model_name} - Val', linestyle='-', marker='s')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training and Validation Loss Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved loss curves to {save_path}")
    
    plt.close()


def plot_metrics_comparison(results_dict, save_path=None):
    """
    Plot comparison of metrics across models.
    
    Args:
        results_dict: Dictionary mapping model names to metrics dicts
        save_path: Path to save figure
    """
    model_names = list(results_dict.keys())
    metrics_names = ['bleu', 'token_accuracy', 'exact_match']
    metrics_labels = ['BLEU Score', 'Token Accuracy', 'Exact Match']
    
    x = np.arange(len(model_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, (metric, label) in enumerate(zip(metrics_names, metrics_labels)):
        values = [results_dict[model][metric] for model in model_names]
        ax.bar(x + i * width, values, width, label=label)
    
    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(model_names)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.0)
    
    # Add value labels on bars
    for i, (metric, label) in enumerate(zip(metrics_names, metrics_labels)):
        values = [results_dict[model][metric] for model in model_names]
        for j, v in enumerate(values):
            ax.text(j + i * width, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved metrics comparison to {save_path}")
    
    plt.close()


def plot_length_analysis(length_results, model_name, save_path=None):
    """
    Plot performance vs docstring length.
    
    Args:
        length_results: Dictionary with length bins and scores
        model_name: Name of model
        save_path: Path to save figure
    """
    bins = list(length_results.keys())
    bleu_scores = [length_results[bin_name]['avg_bleu'] for bin_name in bins]
    counts = [length_results[bin_name]['count'] for bin_name in bins]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # BLEU by length
    ax1.bar(bins, bleu_scores, color='steelblue')
    ax1.set_xlabel('Docstring Length', fontsize=12)
    ax1.set_ylabel('Average BLEU Score', fontsize=12)
    ax1.set_title(f'{model_name} - Performance vs Length', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, v in enumerate(bleu_scores):
        ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # Sample counts
    ax2.bar(bins, counts, color='coral')
    ax2.set_xlabel('Docstring Length', fontsize=12)
    ax2.set_ylabel('Number of Samples', fontsize=12)
    ax2.set_title(f'{model_name} - Sample Distribution', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, v in enumerate(counts):
        ax2.text(i, v + max(counts)*0.01, str(v), ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved length analysis to {save_path}")
    
    plt.close()
