from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging
import os

def __load_model(name="gpt2", device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name, output_hidden_states=True).to(device)
    model.eval()
    return tokenizer, model

def ensure_model_cached(model_name="gpt2", offline=False, device="cpu", verbose=True):
    """
    Ensures the specified Hugging Face model and tokenizer are cached and loaded on the desired device.
    
    Args:
        model_name (str): Model identifier from Hugging Face Hub.
        offline (bool): If True, forces local-only loading.
        device (str): 'cpu' or 'cuda' to control model placement.
        verbose (bool): If True, prints status messages.
    
    Returns:
        tokenizer, model: Loaded tokenizer and model on the specified device.
    """
    if offline:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("TRANSFORMERS_OFFLINE", None)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=offline)
        model = AutoModel.from_pretrained(model_name, local_files_only=offline)
        model.to(device)
        if verbose:
            print(f"✅ Loaded '{model_name}' on {device} from {'local cache' if offline else 'Hugging Face Hub'}")
        return tokenizer, model
    except Exception as e:
        print(f"❌ Failed to load '{model_name}': {e}")
        return None, None
