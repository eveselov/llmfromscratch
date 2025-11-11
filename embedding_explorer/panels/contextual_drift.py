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
import numpy as np
from core.plot_embeddings import plot_embedding_trajectories
from core.projector import reduce_dims

def render():
    st.subheader("🌀 Contextual Drift Explorer")
    st.write("Visualize how multiple tokens' embeddings change as more context is added.")

    # Input text
    full_text = st.text_input("Enter full text", "The quick brown fox jumps over the lazy dog")

    # Tokenizer preview
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    token_ids = tokenizer(full_text)["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    token_labels = [f"{i}: {tok}" for i, tok in enumerate(tokens)]

    # Token selection
    selected_labels = st.multiselect("Select token positions", options=token_labels, default=[f"3: {tokens[3]}"])
    selected_positions = [int(label.split(":")[0]) for label in selected_labels]

    # Projection method
    method = st.selectbox("Projection method", ["pca", "tsne", "umap"])

    visualize = st.button("Visualize drift")

    if visualize:
        model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
        model.eval()

        full_input_ids = tokenizer(full_text, return_tensors="pt")["input_ids"][0]
        token_ids = full_input_ids.tolist()

        trajectories = []
        for pos in selected_positions:
            tracked_token_id = token_ids[pos]
            tracked_token_str = tokenizer.convert_ids_to_tokens(tracked_token_id)

            # Collect embeddings as context grows
            embeddings = []
            for i in range(pos + 1, len(token_ids) + 1):
                partial_input = torch.tensor([token_ids[:i]])
                with torch.no_grad():
                    outputs = model(partial_input)
                hidden_states = outputs.hidden_states[-1]  # last layer
                embeddings.append(hidden_states[0][pos].numpy())

            reduced = reduce_dims(np.array(embeddings), method=method)
            trajectories.append({
                "points": reduced,
                "label": f"{tracked_token_str} @ {pos}"
            })

        # Plot
        fig = plot_embedding_trajectories(
            trajectory_groups=[{
                "label": "Contextual Drift",
                "trajectories": trajectories
            }],
            title=f"Contextual Drift Trajectories ({method.upper()})"
        )
        st.pyplot(fig)