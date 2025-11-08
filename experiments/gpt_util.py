# Define Prerequisites - From Chapter 3 andChapter 4
# --------------------------------------------------

import torch
import torch.nn as nn
import tiktoken

# Configuration of the small GPT-2 model

GPT_CONFIG_124M = {
  "vocab_size": 50257, # Vocabulary size consistent with BPE tokenizer
  "context_length": 1024, # Context length
  "emb_dim": 768, # Embedding dimension (12 groups by 64 dimensions)
  "n_heads": 12, # Number of attention heads
  "n_layers": 12, # Number of layers in transformer
  "drop_rate": 0.1, # Dropout rate for learning
  "qkv_bias": False # Query-Key-Value bias
}

# Reduce Context Length

GPT_CONFIG_124M_256 = {
  "vocab_size": 50257, # Vocabulary size consistent with BPE tokenizer
  "context_length": 256, # Context length - REDUCED FROM 1024 to 256 tokens - to allow training on laptop
  "emb_dim": 768, # Embedding dimension (12 groups by 64 dimensions)
  "n_heads": 12, # Number of attention heads
  "n_layers": 12, # Number of layers in transformer
  "drop_rate": 0.1, # Dropout rate for learning
  "qkv_bias": False # Query-Key-Value bias
}

# Import Helpers from Appendix
# ----------------------------

def print_model_stats(model):
    num_params = sum(p.numel() for p in model.parameters())
    num_layers = sum(1 for _ in model.children())

    # To print context_size we assume presence of custom property "context_size" in the model.
    # Our implementation of GPTModel in the following chapters provides that field.
    context_size = getattr(model, 'context_size', None) or "Unknown"

    print(f"Model has {num_params:,} parameters across {num_layers} layers. {int(num_params*4/1000000)} MB params, {int(3*num_params*4/1000000)}-{int(4*num_params*4/1000000)} MB with grad overhead")
    print(f"Maximum context size: {context_size}")

# Import dataloader from Chapter2
# -------------------------------
from torch.utils.data import Dataset, DataLoader

class GPTDatasetV1(Dataset):
    def __init__(self, text, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        token_ids = tokenizer.encode(text)
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk)) 
            
    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
    
def create_dataloaderV1(text, batch_size=4, max_length=256,
                        stride=128, shuffle=True, drop_last=True,
                        num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(text, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    return dataloader 

# Import MultiHeadAttention from Chapter 3
# ----------------------------------------

# Multi-head attention with weight split
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert(d_out% num_heads == 0), "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # Reduces the projection dim to match the desired output dim
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_in, d_out) # Uses a Linear layerto combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        # Tensor shape: (b, num_tokens, d_out)
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Tensorshape (b, num_tokens, d_out)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transposes from shape (d, num_tokens, num_heads, head_dim) to (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Computes dot products for each head
        attn_scores = queries @ keys.transpose(2, 3)
        # Masks truncated to the number of tokens
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Uses the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Tensor shape: (b, num_tokens, n_heads, head_dim)
        context_vecs = (attn_weights @ values).transpose(1, 2)
        # Combines heads, where self.d_out = self.num_heafs * self.head_dim
        context_vecs = context_vecs.contiguous().view(b, num_tokens, self.d_out)
        # Adds an optional linear projection
        context_vecs = self.out_proj(context_vecs)

        return context_vecs
    
# Import the GPT model from Chapter 4
# -----------------------------------

# Normalization as NN Layer
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5 # Protects from division by zero

        # Add trainable parameters to allow learning model's performance
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

# GELU activation module
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))
        ))

# FeedForward Unit
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]), # Expands to 4x hidden dimension: 768->3072
            GELU(),                                        # 3072->3072
            nn.Linear(4 * cfg["emb_dim"],cfg["emb_dim"]),  # Collapses back to model dimension: 3072->768
        )
        
    def forward(self, x):
        return self.layers(x)

# Define Transformer Block for GPT
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"]) # Drop to be applied to each (sic!) of shortcuts

    def forward(self, x):
        shortcut = x # SHortcut connection for attention block
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x
    
# GPT Model
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.context_size = cfg["context_length"]

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False) # expands to vocab_size

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx) # converts token ids into token embeddings
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device)) # converts position into pos emb
        x = tok_embeds + pos_embeds # Computes combined token embeddings
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x) # vocab_size output produces scores for all potential words at each token position
        return logits
    
# A function for GPT model to generate text
def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx is a (batch, n_tokens) array of indices in the current context
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:] # crops current context if it exceeds model's context size
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :] # focus only on the last step
        probas = torch.softmax(logits, dim=-1) # shape is (batch, vocab_size). Not really needed, just for intuition
        idx_next = torch.argmax(probas, dim=-1, keepdim=True) # shape is (batch, 1)
        idx = torch.cat((idx, idx_next), dim=1) # appends sampled index to the running sequence. idx shape is (batch, n_tokens + 1)
    return idx