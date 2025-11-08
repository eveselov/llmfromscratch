from transformers import AutoModel, AutoTokenizer

def load_model(name="gpt2", device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name, output_hidden_states=True).to(device)
    model.eval()
    return tokenizer, model