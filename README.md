# Assignment Deliverables

This folder contains all materials required for submission.

## Contents

### 1. Source Code
- Located in the main repository
- `src/models/` - All three model implementations
- `train.py` - Training script
- `evaluate.py` - Evaluation script
- `visualize.py` - Visualization script

### 2. Trained Models
- `checkpoints/vanilla_rnn_best.pth`
- `checkpoints/lstm_best.pth`
- `checkpoints/lstm_attention_best.pth`
- `checkpoints/vocabularies.pth`

### 3. Report
- `REPORT.md` - Comprehensive experimental report
- Can be converted to PDF using: `pandoc REPORT.md -o REPORT.pdf`

### 4. Results
- `test_results.json` - Quantitative evaluation metrics
- `training_curves.png` - Training and validation loss plots
- `metrics_comparison.png` - Model comparison visualization

### 5. Attention Visualizations
- `attention_heatmaps/` - 5 attention visualization examples
- Each shows source, target, prediction, and attention weights

### 6. Documentation
- `README.md` - Complete usage instructions
- `QUICK_START.md` - Fast setup guide
- All code is well-documented with docstrings

## How to Use

1. **View Results:** Check `test_results.json` and PNG files
2. **Read Report:** Open `REPORT.md`
3. **Run Code:** Follow instructions in `../README.md`
4. **Reproduce:** Use Docker or run scripts directly

## Reproducibility

All experiments can be reproduced using:
```bash
# With Docker
docker-compose up --build

# Without Docker
pip install -r requirements.txt
python train.py
python evaluate.py
python visualize.py
```


