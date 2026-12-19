# How the model works

[Setup and run instructions](../README.md#run-the-project) · [Training screenshot](../docs/training-run.png)

## From text to a training batch

1. [dataloader.py](dataloader.py) downloads the corpus to `shakespeare.txt` and skips the download if the file already exists.
2. [tokenizer.py](tokenizer.py) trains a tokenizer with the Hugging Face Tokenizers library. It splits text into bytes and learns frequent pairs using byte pair encoding (BPE). It writes the vocabulary, merge rules and decoder settings to `shakespeare_tokenizer.json`.
3. [data.py](data.py) encodes the corpus and splits the token stream in order. The first 90% is used for training and the last 10% for validation. Each batch contains 32 random windows of 128 tokens from a single split.

For a four-token window, the alignment looks like this.

```text
Input     t0  t1  t2  t3
Target    t1  t2  t3  t4
```

Each position predicts the following token. A triangular mask blocks attention to later positions, so the model can train on all 128 targets in parallel without seeing ahead.

With the dependency versions in [requirements.txt](../requirements.txt), the corpus produced 389,090 tokens, split into 350,181 for training and 38,909 for validation. The tokenizer learns its vocabulary from the full corpus before the split. Validation measures next-token loss on a held-out suffix, but the vocabulary has seen that suffix.

## Decoder architecture

[model.py](model.py) adds learned token and position embeddings. Four decoder blocks process the result, followed by layer normalization and a linear projection to vocabulary logits.

| Stage | Shape for one training batch |
| --- | --- |
| Input token IDs | 32 × 128 |
| Token and position embeddings added together | 32 × 128 × 128 |
| Query, key or value in a single attention head | 32 × 128 × 32 |
| Attention scores per head | 32 × 128 × 128 |
| Feed-forward hidden layer | 32 × 128 × 512 |
| Output logits | 32 × 128 × 3,000 |

Each block uses four attention heads. Each head divides its query–key dot products by √32 before masking and softmax. Concatenating the heads restores the 128-dimensional representation. Layer normalization comes before each attention and feed-forward layer. A residual connection wraps each one. The feed-forward layer uses GELU. Dropout is set to 0.1.

## Training and evaluation

[train.py](train.py) minimizes cross-entropy with AdamW at a learning rate of `3e-4`. At each evaluation it disables dropout and averages 200 randomly sampled batches per split. These are selected entries from the recorded run.

| Step | Training loss | Validation loss |
| ---: | ---: | ---: |
| 0 | 8.0387 | 8.0402 |
| 1,000 | 3.8873 | 4.2580 |
| 2,000 | 3.4380 | 4.0856 |
| 2,500 | 3.2985 | **4.0775** |
| 3,000 | 3.1610 | 4.0882 |
| 4,999 | 2.7006 | 4.2132 |

The last evaluation runs before the final optimizer update. Training and sampling use random draws without a fixed seed, so values and generated text vary across runs.

## Sampling

The training script starts with token ID 0 (the tokenizer’s `[UNK]` token) and generates one token at a time. Each prediction uses at most the last 128 tokens. The sampler divides logits by a temperature of 0.8, filters to the top 40 scores and samples from the resulting distribution.

<details>
<summary>Another sample from the original Task 1 submission</summary>

```text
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

</details>
