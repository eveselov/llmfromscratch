# Contextual drift: how the embedding of a token evolves as more context is added.
#
# 🧠 What This Does
# - Tracks a token’s embedding as more tokens are added to the input.
# - Uses the final layer’s output to capture contextualized embeddings.
# - Projects the trajectory to 2D using PCA.
# - Plots how the token’s meaning shifts with growing context.

import streamlit as st
import torch
from transformers import GPT2Tokenizer, GPT2Model
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

def render():
    st.subheader("🌀 Contextual Drift Explorer")
    st.write("Visualize how a token's embedding changes as more context is added.")

    # Input text and token selection
    full_text = st.text_input("Enter full text", "The quick brown fox jumps over the lazy dog")
    token_position = st.slider("Token position to track", min_value=0, max_value=len(full_text.split()) - 1, value=0)
    visualize = st.button("Visualize drift")

    if visualize:
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
        model.eval()

        # Tokenize full text
        full_input_ids = tokenizer(full_text, return_tensors="pt")["input_ids"][0]
        token_ids = full_input_ids.tolist()
        tracked_token_id = token_ids[token_position]
        tracked_token_str = tokenizer.convert_ids_to_tokens(tracked_token_id)

        # Collect embeddings as context grows
        embeddings = []
        for i in range(token_position + 1, len(token_ids) + 1):
            partial_input = torch.tensor([token_ids[:i]])
            with torch.no_grad():
                outputs = model(partial_input)
            hidden_states = outputs.hidden_states[-1]  # last layer
            embeddings.append(hidden_states[0][token_position].numpy())

        # Reduce to 2D
        pca = PCA(n_components=2)
        reduced = pca.fit_transform(embeddings)

        # Compute padding
        # Padding ensures the plot has breathing room even if all points are nearly identical.
        # Explicit limits prevent Matplotlib from trying to auto-scale a near-zero range, which can cause rendering instability.
        # DPI control keeps memory usage predictable.
  
        x_vals, y_vals = reduced[:, 0], reduced[:, 1]
        x_pad = (x_vals.max() - x_vals.min()) * 0.2 or 1e-4
        y_pad = (y_vals.max() - y_vals.min()) * 0.2 or 1e-4

        # Plot with safe limits
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        ax.plot(x_vals, y_vals, marker='o')
        for i, (x, y) in enumerate(reduced):
            ax.text(x + x_pad * 0.1, y + y_pad * 0.1, f"Context {i + token_position + 1}", fontsize=9)
        ax.set_xlim(x_vals.min() - x_pad, x_vals.max() + x_pad)
        ax.set_ylim(y_vals.min() - y_pad, y_vals.max() + y_pad)
        ax.set_title(f"Contextual drift of token '{tracked_token_str}'")
        ax.grid(True)
        st.pyplot(fig)
