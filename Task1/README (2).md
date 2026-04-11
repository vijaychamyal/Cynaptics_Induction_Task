# GPT-2 Character-Level Language Model

A decoder-only Transformer implementation trained on Shakespeare's works to generate text in Shakespearean style.

## Project Structure

```
.
├── dataloader.py       # Downloads the Tiny Shakespeare dataset
├── tokenizer.py        # Trains a BPE tokenizer on the dataset
├── data.py            # Prepares batches for training
├── model.py           # GPT-2 architecture implementation
├── train.py           # Training loop and text generation
└── README.md          # This file
```

## Setup

### Requirements

```bash
pip install torch tokenizers requests
```

### Dataset

The project uses the Tiny Shakespeare dataset (approximately 40,000 lines from Shakespeare's plays).

## Running the Code

### Step 1: Download the Dataset

```bash
python dataloader.py
```

This downloads `shakespeare.txt` from the official repository.

### Step 2: Train the Tokenizer

```bash
python tokenizer.py
```

This creates a BPE tokenizer with a vocabulary size of 3,000 tokens and saves it as `shakespeare_tokenizer.json`.

### Step 3: Train the Model

```bash
python train.py
```

This trains the GPT-2 model and generates sample text. The trained model is saved as `shakespeare_model.pt`.

## Model Architecture

### Hyperparameters

- **Embedding dimension**: 128
- **Number of attention heads**: 4
- **Number of transformer layers**: 4
- **Block size (context length)**: 128 tokens
- **Batch size**: 32
- **Learning rate**: 3e-4
- **Training iterations**: 5,000
- **Dropout**: 0.1

### Architecture Components

1. **Token and Positional Embeddings**: Convert input tokens to dense vectors and add positional information
2. **Transformer Blocks** (4 layers):
   - Layer Normalization
   - Multi-Head Masked Self-Attention (4 heads)
   - Feed-Forward Network (expansion factor of 4)
   - Residual connections
3. **Output Projection**: Maps hidden states to vocabulary logits

### Model Size

Approximately 1.3 million trainable parameters.

## Sample Generated Text

```
Whilst you, whiles our dear God's sake, goil'd
May the regal seat of you,
Till I would have reward my brother's fault?
Fourth Citizen:
The king hath ta'en the regal crown
In truth of your queen's life, to make a princecial charge
And bid this the Duke of Hereford,
And then have prevented, I to England.
In God, this same ancient day for this royal prince!
Where is not the father of this?
Methinks I am contented
As I would not for this? nor my state heard.
Were it my Lord of this blood?
Second Citizen:
Let me be contented, my lord.
Third Citizen:
I'll hear me speak for him.
BRUTUS:
What then?
Second Citizen:
Here's a man of tune of honour;
When you shall not stand in such work. Thou, be the
look'd for consul.
Second Senator:
I have thought that is gone. I'll leave you
brift you talk of, and well, and
tricians.
SICINIUS:
We shall, and they are
In your good people's name.
COMINIUS:
I'll go to the people,
Your voices speak more.
CORIOLANUS:
You have but so,
We have a tempted me to this man.
What customary of my friends:
Though we could show us what we will give
The peopleings have to do, and not want:
Your name, but remember we all,
But that you shall have to do,
Your friends, that we have made you and fear
```

## Training Process

The model is trained using:
- **Loss function**: Cross-entropy loss
- **Optimizer**: AdamW
- **Evaluation**: Periodic validation every 500 steps
- **Generation parameters**: Temperature = 0.8, Top-k = 40

Training continues for 5,000 iterations with loss evaluation on both training and validation sets.

## Key Implementation Details

### Masked Self-Attention

Implements causal masking to prevent the model from attending to future tokens during training.

### Multi-Head Attention

Splits the embedding dimension across multiple attention heads, allowing the model to attend to different representation subspaces.

### Feed-Forward Network

Two-layer MLP with GELU activation and 4x expansion factor.

### Text Generation

Uses temperature scaling and top-k sampling for controlled randomness in generation.

## Notes

- The model uses BPE (Byte Pair Encoding) tokenization for sub-word level modeling
- Training is performed on GPU if available, otherwise falls back to CPU
- The architecture follows the GPT-2 design with pre-normalization (Layer Norm before attention/FFN)
