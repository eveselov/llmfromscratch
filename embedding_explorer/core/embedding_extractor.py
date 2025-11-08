import torch

def extract_embeddings(model, tokenizer, text, layer=-1):
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    hidden_states = outputs.hidden_states
    return hidden_states[layer][0]  # shape: [seq_len, hidden_dim]