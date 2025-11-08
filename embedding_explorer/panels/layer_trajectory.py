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
import matplotlib.pyplot as plt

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

        # Get token embeddings across layers
        token_embeddings = [layer[0][token_index].numpy() for layer in hidden_states]

        # Reduce to 2D with PCA
        pca = PCA(n_components=2)
        reduced = pca.fit_transform(token_embeddings)

        # Plot trajectory
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(reduced[:, 0], reduced[:, 1], marker='o')
        for i, (x, y) in enumerate(reduced):
            ax.text(x + 0.01, y + 0.01, f"Layer {i}", fontsize=9)
        ax.set_title(f"Trajectory of token '{tokenizer.convert_ids_to_tokens(inputs['input_ids'][0][token_index])}'")
        ax.grid(True)
        st.pyplot(fig)