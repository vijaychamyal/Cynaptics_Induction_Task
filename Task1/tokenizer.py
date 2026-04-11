from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
import os

tokenizer_path = "shakespeare_tokenizer.json"
dataset_path = "shakespeare.txt"


def train_tokenizer(vocab_size=3000):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Please run dataloader.py first."
        )
    
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    tokenizer.decoder = ByteLevelDecoder()
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]"]
    )
    
    tokenizer.train([dataset_path], trainer)
    tokenizer.save(tokenizer_path)
    
    print(f"Tokenizer trained and saved to {tokenizer_path}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    
    return tokenizer


if __name__ == "__main__":
    train_tokenizer(vocab_size=3000)