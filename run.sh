#!/usr/bin/env bash

# Text-to-Python Code Generation - Single Script Runner with Resumption Support
# This script intelligently resumes from where it left off if interrupted

echo "=========================================="
echo "Text-to-Python Code Generation"
echo "Seq2Seq Models (RNN, LSTM, LSTM+Attention)"
echo "=========================================="
echo ""

# Check if running in Docker or local
if [ -f /.dockerenv ]; then
    echo "Running in Docker container"
else
    echo "Running in local environment"
    
    # Check if virtual environment exists
    if [ ! -d "venv" ]; then
        echo ""
        echo "Creating virtual environment..."
        python3 -m venv venv
    fi
    
    # Activate virtual environment
    echo "Activating virtual environment..."
    source venv/bin/activate
    
    # Install requirements
    echo ""
    echo "Installing requirements..."
    pip install -q --upgrade pip
    pip install -q -r requirements.txt
fi

# Check for training progress file
PROGRESS_FILE="checkpoints/training_progress.json"
if [ -f "$PROGRESS_FILE" ]; then
    echo ""
    echo "📊 Found existing training progress!"
    echo "   The script will resume from where it left off."
    echo "   To start fresh, delete: $PROGRESS_FILE"
    echo ""
fi

echo ""
echo "=========================================="
echo "STEP 1: Training All Models"
echo "========================================"
echo ""
python train.py

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ ERROR: Training failed!"
    echo "   Progress saved. Re-run this script to resume."
    exit 1
fi

echo ""
echo "✅ Training completed!"
echo ""

# Check if evaluation results already exist
if [ -f "results/test_results.json" ]; then
    echo "=========================================="
    echo "⏭️  Evaluation results already exist"
    echo "=========================================="
    echo "Skipping standard evaluation..."
    echo ""
else
    echo ""
    echo "=========================================="
    echo "STEP 2: Evaluating Models on Test Set"
    echo "=========================================="
    echo ""
    python evaluate.py
    
    if [ $? -ne 0 ]; then
        echo ""
        echo "❌ ERROR: Evaluation failed!"
        exit 1
    fi
fi

# Check if visualizations already exist
if [ -f "visualizations/training_curves.png" ]; then
    echo ""
    echo "=========================================="
    echo "⏭️  Visualizations already exist"
    echo "=========================================="
    echo "Skipping visualization generation..."
    echo ""
else
    echo ""
    echo "=========================================="
    echo "STEP 3: Generating Attention Visualizations"
    echo "=========================================="
    echo ""
    python visualize.py
    
    if [ $? -ne 0 ]; then
        echo ""
        echo "❌ ERROR: Visualization failed!"
        exit 1
    fi
fi

echo ""
echo "=========================================="
echo "ALL STEPS COMPLETED SUCCESSFULLY!"
echo "=========================================="
echo ""
echo "Results:"
echo "  - Checkpoints: ./checkpoints/"
echo "  - Results: ./results/"
echo "  - Visualizations: ./visualizations/"
echo ""
echo "Check results/ for test metrics and training history"
echo "Check visualizations/ for plots and attention heatmaps"
echo ""
