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
import numpy as np
from core.plot_embeddings import plot_embedding_trajectories
from core.projector import reduce_dims

def render():
    st.subheader("📈 Layer Trajectory Explorer")
    st.write("Visualize how multiple tokens evolve across GPT-2 layers.")

    # Input text
    text = st.text_input("Enter text", "The quick brown fox jumps over the lazy dog")

    # Tokenizer preview
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    token_ids = tokenizer(text)["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    token_labels = [f"{i}: {tok}" for i, tok in enumerate(tokens)]

    # Token selection
    selected_labels = st.multiselect("Select token positions", options=token_labels, default=[f"3: {tokens[3]}"])
    selected_positions = [int(label.split(":")[0]) for label in selected_labels]

    # Projection method
    method = st.selectbox("Projection method", ["pca", "tsne", "umap"])

    visualize = st.button("Visualize trajectories")

    if visualize and selected_positions:
        model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
        model.eval()

        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        hidden_states = outputs.hidden_states  # list of [batch, seq_len, hidden_dim]

        # Prepare trajectories for selected token positions
        trajectories = []
        for pos in selected_positions:
            token_label = tokens[pos]
            embeddings = [layer[0][pos].numpy() for layer in hidden_states]
            reduced = reduce_dims(np.array(embeddings), method=method)
            trajectories.append({
                "points": reduced,
                "label": f"{token_label} @ {pos}"
            })

        # Plot
        fig = plot_embedding_trajectories(
            trajectory_groups=[{
                "label": "Layer Trajectory",
                "trajectories": trajectories
            }],
            title=f"Layer-wise Embedding Trajectories ({method.upper()})"
        )
        st.pyplot(fig)