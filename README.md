# Tiny Shakespeare Transformer in PyTorch

I built a decoder-only language model in PyTorch for [Task 1 of the Cynaptics Club induction at IIT Indore](https://github.com/ASR-CuriousOne/Cynaptics_Induction_Task/blob/bde5570d2937265b85b833093456f6e469986474/Task1/README.md). The model learns to predict the next token in a play. It uses a byte-level BPE tokenizer and trains from randomly initialized weights.

I implemented [causal self-attention, multi-head attention and the decoder blocks](Task1/model.py) using PyTorch layers. The model has **1,579,192 trainable parameters** with a vocabulary of 3,000 tokens.

## Run the project

From the repository root, create an environment with Python 3.12 and install the dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# Optional on Linux without a GPU, uncomment the next line for CPU-only PyTorch.
# python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Run all three scripts from `Task1/`. They read and write files relative to the working directory.

```bash
cd Task1
python dataloader.py
python tokenizer.py
python train.py
```

The first two scripts download [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) and train the tokenizer. The training script runs 5,000 optimization steps, saves the final weights to `shakespeare_model.pt` and generates 500 new tokens. Training uses CUDA when available and falls back to CPU.

Keep `shakespeare_tokenizer.json` with its matching weights. Running `train.py` again starts a fresh model and overwrites the checkpoint.

## What the model learned

In the [recorded training run](docs/training-run.png), the lowest logged validation loss was **4.0775 at step 2,500**. Training loss kept falling after that, while validation loss rose to 4.2132 by the last evaluation. This suggests overfitting. Saving the lowest-loss checkpoint would make it possible to compare samples from the two stages.

An excerpt from the same run shows the model picking up speaker labels and dialogue formatting.

```text
MONTAGUE:
And so I am I, my lord.

PRINCE EDWARD:
Under your grace, I would hear this,
Nor I have deserved it.
```

[Model design, training settings and more sample output](Task1/README.md)
