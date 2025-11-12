# Predicting Digits of Pi

An experimental machine learning project that attempts to predict digits of Pi using a neural network. This project explores whether a deep learning model can learn patterns in the sequence of Pi digits by encoding digit positions as binary combination representations.

## Overview

This project implements a novel approach to predicting Pi digits by:
1. Converting raw Pi digits into structured CSV format
2. Encoding digit positions as binary strings using mathematical combinations
3. Training a deep residual neural network to predict the next digit based on position encoding

The core hypothesis is that by representing positions as unique binary combinations (C(20,10) = 184,756 combinations), the model might discover patterns in how Pi digits relate to their positions.

## Project Structure

```
.
├── digits.txt                    # Raw Pi digits file (input)
├── convert_digits_to_csv.py      # Converts digits.txt to position-based CSV
├── pi_digits.csv                 # Output: position and digit value pairs
├── convert_to_combination_csv.py # Converts positions to binary combination encoding
├── pi_digits_combinations.csv    # Output: binary strings and digit values
├── train_pi_model.py             # Main training script for the neural network
├── pi_model.pth                  # Trained model checkpoint
├── training_stats.png            # Training/validation loss and accuracy plots
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## How It Works

### Step 1: Digit Conversion (`convert_digits_to_csv.py`)

Converts raw Pi digits from `digits.txt` into a structured CSV format:
- Reads digits from `digits.txt`
- Removes the "3." prefix if present
- Creates `pi_digits.csv` with columns: `position`, `value`
- Each row represents one decimal digit with its position in the sequence

**Usage:**
```bash
python convert_digits_to_csv.py
```

### Step 2: Combination Encoding (`convert_to_combination_csv.py`)

Maps each digit position to a unique binary string representation using mathematical combinations:
- Uses C(20,10) = 184,756 unique combinations
- Each position is mapped to a combination index
- The combination is converted to a 20-bit binary string (10 ones, 10 zeros)
- Creates `pi_digits_combinations.csv` with columns: `combination_binary`, `digit_value`

**Configuration:**
- `N = 20`: Total number of items
- `K = 10`: Number of items to choose
- This creates 184,756 unique binary patterns

**Usage:**
```bash
python convert_to_combination_csv.py
```

### Step 3: Model Training (`train_pi_model.py`)

Trains a deep residual neural network to predict Pi digits:

**Architecture:**
- **Input**: 20-bit binary string (from combination encoding)
- **Hidden Layers**: 1024 units with 7 residual blocks
- **Output**: 10 classes (digits 0-9)
- **Activation**: GELU with LayerNorm
- **Regularization**: Dropout (15%) and label smoothing (5%)

**Training Features:**
- AdamW optimizer with weight decay
- OneCycle learning rate scheduler
- Label smoothing for better generalization
- Real-time training statistics visualization
- Model checkpointing

**Configuration:**
- `TRAIN_SIZE = 10000`: Training samples
- `VAL_SIZE = 1000`: Validation samples
- `BATCH_SIZE = 10000`: Batch size
- `NUM_EPOCHS = 10000`: Maximum training epochs
- `HIDDEN_SIZE = 1024`: Hidden layer size
- `NUM_RESIDUAL_BLOCKS = 7`: Number of residual blocks

**Usage:**
```bash
python train_pi_model.py
```

The script will:
- Load data from `pi_digits_combinations.csv`
- Initialize the neural network
- Train for the specified number of epochs
- Save the model to `pi_model.pth`
- Generate `training_stats.png` with loss and accuracy curves

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

**Dependencies:**
- `torch` - PyTorch for neural network training
- `numpy` - Numerical operations
- `termcolor` - Colored terminal output
- `matplotlib` - Plotting training statistics

## Workflow

1. **Prepare Input Data**: Place your Pi digits in `digits.txt` (one continuous string, optionally starting with "3.")

2. **Convert to CSV**: Run `convert_digits_to_csv.py` to create `pi_digits.csv`

3. **Encode Combinations**: Run `convert_to_combination_csv.py` to create `pi_digits_combinations.csv`

4. **Train Model**: Run `train_pi_model.py` to train the neural network

5. **Monitor Training**: Check `training_stats.png` for real-time training progress

## Model Architecture Details

The `PiPredictor` model uses a residual MLP architecture:

```
Input (20-bit binary) 
  ↓
Linear Projection (20 → 1024)
  ↓
[Residual Block 1] → [Residual Block 2] → ... → [Residual Block 7]
  ↓
LayerNorm
  ↓
Output Layer (1024 → 10)
  ↓
Softmax → Digit Prediction (0-9)
```

Each residual block contains:
- LayerNorm
- Linear layer → GELU → Dropout
- Linear layer → Dropout
- Residual connection

## Notes

- This is an experimental project exploring whether neural networks can learn patterns in Pi digits
- The combination encoding approach provides a unique way to represent positions
- The model attempts to memorize and generalize patterns in the digit sequence
- Results may vary depending on the amount of training data and model capacity

## Output Files

- `pi_digits.csv`: Position-based digit data
- `pi_digits_combinations.csv`: Binary-encoded digit data
- `pi_model.pth`: Trained model checkpoint (includes model weights, optimizer state, and training history)
- `training_stats.png`: Visualization of training/validation loss and accuracy over epochs

