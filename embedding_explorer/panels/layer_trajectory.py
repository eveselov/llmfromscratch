# 🧠 What This Does
# - Lets you input a sentence and select a token index.
# - Extracts that token’s embedding from each GPT-2 layer.
# - Projects the trajectory to 2D using PCA.
# - Plots the path across layers with labels.

# 🛠️ Next Steps You Could Add
# - Token selection by name instead of index.
# - Support for other models (BERT, LLaMA).
# - UMAP or t-SNE projection toggle.
# - Export trajectory data as JSON or CSV.

import streamlit as st
import torch
from transformers import GPT2Tokenizer, GPT2Model
from sklearn.decomposition import PCA
# import matplotlib.pyplot as plt

from core.plot_embeddings import plot_embedding_trajectories

def render():
    st.subheader("📈 Layer Trajectory Explorer")
    st.write("Visualize how a token's embedding changes across GPT-2 layers.")

    # Input text and token selection
    text = st.text_input("Enter text", "The quick brown fox jumps over the lazy dog")
    token_index = st.slider("Select token index", min_value=0, max_value=len(text.split()) - 1, value=3)
    visualize = st.button("Visualize trajectory")

    if visualize:
        # Load model and tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
        model.eval()

        # Tokenize and run model
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        hidden_states = outputs.hidden_states  # list of [batch, seq_len, hidden_dim]

        token_id = inputs['input_ids'][0][token_index : token_index+1]
        token_str = tokenizer.convert_ids_to_tokens(token_id)

        # Get token embeddings across layers (from batch 0)
        token_embeddings = [layer[0][token_index].numpy() for layer in hidden_states]

        # Reduce to 2D with PCA (Principle Component Analysis)
        pca = PCA(n_components=2)
        reduced = pca.fit_transform(token_embeddings)
       
        group = {
            "label": f"Token {token_str} Trajectory",
            "trajectories": [
                {"points": reduced, "label": token_str},
            ]
        }
        fig = plot_embedding_trajectories([group], title="Layer-wise Embedding Drift")
        st.pyplot(fig)
