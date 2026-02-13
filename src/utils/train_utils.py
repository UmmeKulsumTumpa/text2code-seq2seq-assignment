"""
Training utilities
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import json


def train_epoch(model, data_loader, optimizer, criterion, device, 
                teacher_forcing_ratio, gradient_clip, model_type='vanilla'):
    """
    Train for one epoch.
    
    Args:
        model: Model to train
        data_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss criterion
        device: Device to run on
        teacher_forcing_ratio: Teacher forcing ratio
        gradient_clip: Gradient clipping value
        model_type: Type of model ('vanilla', 'lstm', 'attention')
    
    Returns:
        Average loss for the epoch
    """
    model.train()
    epoch_loss = 0
    
    for batch in tqdm(data_loader, desc='Training'):
        src = batch['src'].to(device)
        tgt = batch['tgt'].to(device)
        src_lengths = batch['src_lengths'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        if model_type == 'attention':
            output, _ = model(src, src_lengths, tgt, teacher_forcing_ratio)
        else:
            output = model(src, src_lengths, tgt, teacher_forcing_ratio)
        
        # Reshape for loss calculation
        # output: [batch, tgt_len, vocab_size]
        # tgt: [batch, tgt_len]
        
        output_dim = output.shape[-1]
        
        # Ignore first token (SOS) in target
        output = output[:, 1:].contiguous().view(-1, output_dim)
        tgt = tgt[:, 1:].contiguous().view(-1)
        
        # Calculate loss
        loss = criterion(output, tgt)
        
        # Backward pass
        loss.backward()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        
        # Update weights
        optimizer.step()
        
        epoch_loss += loss.item()
    
    return epoch_loss / len(data_loader)


def evaluate_epoch(model, data_loader, criterion, device, model_type='vanilla'):
    """
    Evaluate for one epoch.
    
    Args:
        model: Model to evaluate
        data_loader: Validation data loader
        criterion: Loss criterion
        device: Device to run on
        model_type: Type of model ('vanilla', 'lstm', 'attention')
    
    Returns:
        Average loss for the epoch
    """
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            src_lengths = batch['src_lengths'].to(device)
            
            # Forward pass (no teacher forcing during evaluation)
            if model_type == 'attention':
                output, _ = model(src, src_lengths, tgt, teacher_forcing_ratio=0)
            else:
                output = model(src, src_lengths, tgt, teacher_forcing_ratio=0)
            
            # Reshape for loss calculation
            output_dim = output.shape[-1]
            
            output = output[:, 1:].contiguous().view(-1, output_dim)
            tgt = tgt[:, 1:].contiguous().view(-1)
            
            # Calculate loss
            loss = criterion(output, tgt)
            
            epoch_loss += loss.item()
    
    return epoch_loss / len(data_loader)


def train_model(model, train_loader, val_loader, config, model_name, model_type='vanilla', resume=True):
    """
    Complete training loop with checkpoint resumption support.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Configuration object
        model_name: Name for saving checkpoints
        model_type: Type of model ('vanilla', 'lstm', 'attention')
        resume: If True, resume from checkpoint if exists
    
    Returns:
        Dictionary with training history
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}\n")
    
    # Move model to device
    model = model.to(config.DEVICE)
    
    # Define optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    # Learning rate scheduler - reduces LR when validation loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # Ignore padding in loss calculation
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'epochs': []
    }
    
    best_val_loss = float('inf')
    start_epoch = 0
    
    # Check for existing checkpoint to resume from
    resume_path = os.path.join(config.CHECKPOINT_DIR, f'{model_name}_resume.pth')
    best_path = os.path.join(config.CHECKPOINT_DIR, f'{model_name}_best.pth')
    
    if resume and os.path.exists(resume_path):
        print(f"\n🔄 Found existing checkpoint, resuming training...")
        checkpoint = torch.load(resume_path, map_location=config.DEVICE, weights_only=False)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        start_epoch = checkpoint['epoch'] + 1
        history = checkpoint.get('history', history)
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        print(f"✓ Resumed from epoch {start_epoch}")
        print(f"✓ Best validation loss so far: {best_val_loss:.4f}")
        print(f"✓ Continuing training for {config.NUM_EPOCHS - start_epoch} more epochs\n")
    elif os.path.exists(best_path):
        # Check if training already completed
        checkpoint = torch.load(best_path, map_location=config.DEVICE, weights_only=False)
        if checkpoint.get('epoch', -1) >= config.NUM_EPOCHS - 1:
            print(f"\n✅ Training already completed for {model_name}!")
            print(f"✓ Best validation loss: {checkpoint.get('val_loss', 'N/A')}")
            print(f"✓ Skipping to next model...\n")
            return checkpoint.get('history', history)
    else:
        print(f"\n🆕 Starting fresh training...\n")
    
    # Training loop
    for epoch in range(start_epoch, config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion,
            config.DEVICE, config.TEACHER_FORCING_RATIO,
            config.GRADIENT_CLIP, model_type
        )
        
        # Validate
        val_loss = evaluate_epoch(
            model, val_loader, criterion,
            config.DEVICE, model_type
        )
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['epochs'].append(epoch + 1)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        # Update learning rate based on validation loss
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'{model_name}_best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
                'best_val_loss': best_val_loss,
                'history': history
            }, checkpoint_path)
            print(f"✓ Saved best model (val_loss: {val_loss:.4f})")
        
        # Save resume checkpoint after every epoch (for interruption recovery)
        resume_path = os.path.join(config.CHECKPOINT_DIR, f'{model_name}_resume.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_loss': val_loss,
            'train_loss': train_loss,
            'best_val_loss': best_val_loss,
            'history': history
        }, resume_path)
        print(f"✓ Saved resume checkpoint (epoch {epoch+1})")
    
    # Save final model
    final_path = os.path.join(config.CHECKPOINT_DIR, f'{model_name}_final.pth')
    torch.save({
        'epoch': config.NUM_EPOCHS - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_loss': best_val_loss,
        'history': history
    }, final_path)
    
    # Clean up resume checkpoint as training is complete
    resume_path = os.path.join(config.CHECKPOINT_DIR, f'{model_name}_resume.pth')
    if os.path.exists(resume_path):
        os.remove(resume_path)
        print(f"\n✓ Cleaned up resume checkpoint")
    
    print(f"\n{'='*60}")
    print(f"Training completed for {model_name}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"{'='*60}\n")
    
    return history


def load_checkpoint(model, checkpoint_path, device):
    """
    Load model from checkpoint.
    
    Args:
        model: Model instance
        checkpoint_path: Path to checkpoint
        device: Device to load on
    
    Returns:
        Loaded model
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    print(f"Loaded checkpoint from {checkpoint_path}")
    
    if 'val_loss' in checkpoint:
        print(f"Checkpoint val_loss: {checkpoint['val_loss']:.4f}")
    
    return model


def save_history(history, filepath):
    """Save training history to JSON"""
    with open(filepath, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {filepath}")


def beam_search_decode(model, src, src_lengths, tgt_vocab, device, 
                       beam_size=5, max_len=80, model_type='attention',
                       length_penalty_alpha=0.7, temperature=1.0):
    """
    Beam search decoding for better generation quality.
    
    Args:
        model: Trained model
        src: Source sequence [batch_size, src_len]
        src_lengths: Source lengths [batch_size]
        tgt_vocab: Target vocabulary
        device: Device to run on
        beam_size: Beam width
        max_len: Maximum generation length
        model_type: 'attention', 'lstm', or 'vanilla'
        length_penalty_alpha: Length penalty coefficient (0.0 = no penalty, 1.0 = full penalty)
        temperature: Softmax temperature (lower = more confident, higher = more diverse)
    
    Returns:
        predictions: Generated sequences [batch_size, seq_len]
    """
    model.eval()
    batch_size = src.size(0)
    
    with torch.no_grad():
        # Encode source
        if model_type == 'attention':
            # BiLSTM encoder returns encoder_outputs and (hidden, cell)
            encoder_outputs, (hidden, cell) = model.encoder(src, src_lengths)
            # hidden: [num_layers*2, batch, hidden_dim] -> [num_layers, batch, hidden_dim]
            hidden = hidden.view(model.encoder.num_layers, 2, batch_size, -1)
            hidden = hidden[:, 0, :, :]  # Take forward direction
            cell = cell.view(model.encoder.num_layers, 2, batch_size, -1)
            cell = cell[:, 0, :, :]
        elif model_type == 'lstm':
            # LSTM encoder returns (outputs, (hidden, cell))
            _, (hidden, cell) = model.encoder(src, src_lengths)
        else:  # vanilla RNN
            # Vanilla RNN encoder returns (outputs, hidden) - no cell state
            _, hidden = model.encoder(src, src_lengths)
            cell = None
        
        # Initialize beams for each example in batch
        predictions = []
        
        for batch_idx in range(batch_size):
            # Get encoder outputs for this example
            if model_type == 'attention':
                enc_out = encoder_outputs[batch_idx:batch_idx+1]  # [1, src_len, hidden*2]
                src_mask_single = (src[batch_idx:batch_idx+1] != 0)  # [1, src_len]
            else:
                enc_out = None
                src_mask_single = None
            
            # Initial hidden and cell for this example
            h = hidden[:, batch_idx:batch_idx+1, :]  # [num_layers, 1, hidden]
            c = cell[:, batch_idx:batch_idx+1, :] if cell is not None else None
            
            # Beam: list of (sequence, hidden, cell, score)
            beams = [(
                torch.tensor([[tgt_vocab.sos_idx]], device=device),
                h, c, 0.0
            )]
            
            # Generate tokens
            for _ in range(max_len):
                new_beams = []
                
                for seq, hid, cel, score in beams:
                    # If sequence ended, keep it
                    if seq[0, -1].item() == tgt_vocab.eos_idx:
                        new_beams.append((seq, hid, cel, score))
                        continue
                    
                    # Decode one step
                    input_token = seq[:, -1:]  # [1, 1]
                    
                    try:
                        if model_type == 'attention':
                            output, new_h, new_c, _ = model.decoder(
                                input_token, hid, cel, enc_out, src_mask_single
                            )
                        elif model_type == 'lstm':
                            output, new_h, new_c = model.decoder(
                                input_token, hid, cel
                            )
                        else:  # vanilla RNN
                            output, new_h = model.decoder(input_token, hid)
                            new_c = None
                    except Exception as e:
                        print(f"Error in decoder: {e}")
                        print(f"Model type: {model_type}")
                        print(f"Input token shape: {input_token.shape}")
                        raise
                    
                    # Get log probabilities with temperature
                    # Ensure output is a proper tensor with correct shape [batch, vocab_size]
                    if not isinstance(output, torch.Tensor):
                        print(f"Warning: output is not a tensor, type: {type(output)}")
                        continue
                    
                    # Handle different output shapes robustly
                    if output.dim() == 0:
                        # Scalar - something is wrong
                        print(f"Warning: output is scalar, skipping beam")
                        continue
                    elif output.dim() == 1:
                        # [vocab] - already squeezed
                        logits = output / temperature
                    elif output.dim() == 2:
                        # [batch, vocab] -> [vocab] (expected case)
                        logits = output.squeeze(0) / temperature
                    elif output.dim() == 3:
                        # [batch, seq, vocab] -> [vocab]
                        logits = output.squeeze(0).squeeze(0) / temperature
                    else:
                        print(f"Warning: unexpected output dimensions: {output.dim()}")
                        continue
                    
                    # Ensure logits is 1D
                    if logits.dim() != 1:
                        logits = logits.squeeze()
                    
                    # Compute log probabilities
                    log_probs = torch.log_softmax(logits, dim=0)
                    
                    # Get top-k tokens (k cannot exceed vocab size)
                    k = min(beam_size, log_probs.size(0))
                    topk_probs, topk_indices = torch.topk(log_probs, k)
                    
                    # Create new beams
                    for prob, idx in zip(topk_probs, topk_indices):
                        new_seq = torch.cat([seq, idx.unsqueeze(0).unsqueeze(0)], dim=1)
                        # Apply length penalty: score / (length^alpha)
                        seq_len = new_seq.size(1)
                        length_penalty = seq_len ** length_penalty_alpha if length_penalty_alpha > 0 else 1.0
                        new_score = (score + prob.item()) / length_penalty
                        new_beams.append((new_seq, new_h, new_c, new_score))
                
                # Keep top beam_size beams (need to re-normalize scores for fair comparison)
                # Sort by score and keep top beams
                if len(new_beams) > 0:
                    beams = sorted(new_beams, key=lambda x: x[3], reverse=True)[:beam_size]
                else:
                    # If no new beams generated (all skipped), stop generation for this example
                    print(f"Warning: No valid beams generated for batch {batch_idx}, using current best")
                    break
                
                # Early stopping if all beams ended
                if len(beams) > 0 and all(b[0][0, -1].item() == tgt_vocab.eos_idx for b in beams):
                    break
            
            # Select best beam (or create fallback if none exist)
            if len(beams) > 0:
                best_seq = beams[0][0]
            else:
                # Fallback: create sequence with just SOS and EOS
                print(f"Warning: No valid beams for batch {batch_idx}, creating fallback sequence")
                best_seq = torch.tensor([[tgt_vocab.sos_idx, tgt_vocab.eos_idx]], device=device)
            predictions.append(best_seq)
        
        # Pad sequences to same length
        if len(predictions) == 0:
            # Should never happen but safety check
            return torch.zeros(batch_size, max_len, dtype=torch.long, device=device)
        
        max_pred_len = max(p.size(1) if p.dim() > 1 else p.size(0) for p in predictions if p is not None and p.numel() > 0)
        padded_preds = torch.zeros(batch_size, max_pred_len, dtype=torch.long, device=device)
        
        for i, pred in enumerate(predictions):
            if pred is not None and pred.numel() > 0:
                # Ensure pred is 1D for assignment
                pred_1d = pred.squeeze() if pred.dim() > 1 else pred
                pred_len = pred_1d.size(0) if pred_1d.dim() > 0 else 1
                padded_preds[i, :pred_len] = pred_1d[:pred_len]
        
        return padded_preds


def load_history(filepath):
    """Load training history from JSON"""
    with open(filepath, 'r') as f:
        history = json.load(f)
    return history
