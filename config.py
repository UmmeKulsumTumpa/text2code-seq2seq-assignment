"""
Configuration file for Text-to-Python Code Generation Project
"""

import torch

class Config:
    """Configuration class containing all hyperparameters"""
    
    # Data parameters
    DATASET_NAME = "Nan-Do/code-search-net-python"
    MAX_DOCSTRING_LENGTH = 50
    MAX_CODE_LENGTH = 80
    TRAIN_SIZE = 10000  # Increased to match problem statement maximum
    VAL_SIZE = 1000     # Proportionally increased
    TEST_SIZE = 1000    # Proportionally increased
    MIN_FREQ = 2        # Minimum frequency for vocabulary
    
    # Model parameters
    EMBEDDING_DIM = 256
    HIDDEN_DIM = 256
    NUM_LAYERS = 1
    DROPOUT = 0.3
    BIDIRECTIONAL = True  # For attention model encoder
    
    # Training parameters
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 20
    TEACHER_FORCING_RATIO = 0.5
    GRADIENT_CLIP = 1.0
    
    # Special tokens
    PAD_TOKEN = '<PAD>'
    SOS_TOKEN = '<SOS>'
    EOS_TOKEN = '<EOS>'
    UNK_TOKEN = '<UNK>'
    
    # Paths
    CHECKPOINT_DIR = 'checkpoints'
    RESULTS_DIR = 'results'
    VIS_DIR = 'visualizations'
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Seed for reproducibility
    SEED = 42
    
    @classmethod
    def display(cls):
        """Display all configuration parameters"""
        print("=" * 50)
        print("Configuration Parameters")
        print("=" * 50)
        for key, value in cls.__dict__.items():
            if not key.startswith('_') and not callable(value):
                print(f"{key}: {value}")
        print("=" * 50)
