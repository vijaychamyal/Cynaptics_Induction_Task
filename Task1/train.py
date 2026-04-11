import torch
from tokenizers import Tokenizer
from model import GPT2Model 
from data import get_batch, device, vocab_size  

#hyperparameters
max_iters = 5000
eval_interval = 500
eval_iters = 200
learning_rate = 3e-4

#we pass vocab_size into the model so it knows how many tokens exist
model = GPT2Model(vocab_size=vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

print(f"Starting training on {device}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter:4d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print("\ntraining complete")

torch.save(model.state_dict(), 'shakespeare_model.pt')
print("model saved to 'shakespeare_model.pt'")

print("\nGENERATING TEXT\n")

tokenizer = Tokenizer.from_file("shakespeare_tokenizer.json")

context = torch.zeros((1, 1), dtype=torch.long, device=device)

generated_ids = model.generate(
    context, 
    max_new_tokens=500, 
    temperature=0.8, 
    top_k=40
)

generated_text = tokenizer.decode(generated_ids[0].tolist())
print(generated_text)
