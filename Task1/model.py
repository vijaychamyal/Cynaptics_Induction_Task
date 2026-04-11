import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SelfAttentionHead(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout=0.1):
        super().__init__()
        self.head_size = head_size
        
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        
        self.register_buffer(
            'causal_mask',
            torch.tril(torch.ones(block_size, block_size))
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        B, T, C = x.shape
        
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        
        attention_scores = q @ k.transpose(-2, -1)
        attention_scores = attention_scores / math.sqrt(self.head_size)
        
        attention_scores = attention_scores.masked_fill(
            self.causal_mask[:T, :T] == 0,
            float('-inf')
        )
        
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = attention_weights @ v
        return output


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([
            SelfAttentionHead(n_embd, head_size, block_size, dropout)
            for _ in range(n_head)
        ])
        
        self.projection = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        head_outputs = [head(x) for head in self.heads]
        concatenated = torch.cat(head_outputs, dim=-1)
        projected = self.projection(concatenated)
        output = self.dropout(projected)
        return output


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(n_embd)
        self.attention = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.layer_norm2 = nn.LayerNorm(n_embd)
        self.feed_forward = FeedForward(n_embd, dropout)
    
    def forward(self, x):
        x = x + self.attention(self.layer_norm1(x))
        x = x + self.feed_forward(self.layer_norm2(x))
        return x


class GPT2Model(nn.Module):
    def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=4, 
                 block_size=128, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        
        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock(n_embd, n_head, block_size, dropout)
            for _ in range(n_layer)
        ])
        
        self.layer_norm_final = nn.LayerNorm(n_embd)
        self.output_projection = nn.Linear(n_embd, vocab_size)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device
        
        token_emb = self.token_embedding(idx)
        position_emb = self.position_embedding(torch.arange(T, device=device))
        
        x = token_emb + position_emb
        x = self.transformer_blocks(x)
        x = self.layer_norm_final(x)
        logits = self.output_projection(x)
        
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        
        for _ in range(max_new_tokens):
            idx_context = idx[:, -self.block_size:]
            logits, _ = self(idx_context)
            logits = logits[:, -1, :]
            
            logits = logits / temperature
            
            if top_k is not None:
                top_k_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                threshold = top_k_values[:, -1].unsqueeze(-1)
                logits = torch.where(
                    logits < threshold,
                    torch.full_like(logits, float('-inf')),
                    logits
                )
            
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        
        self.train()
        return idx
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)