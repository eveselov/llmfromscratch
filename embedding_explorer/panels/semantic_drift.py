import streamlit as st
import torch
from transformers import GPT2Tokenizer, GPT2Model
import numpy as np
from core.plot_embeddings import plot_embedding_trajectories
from core.projector import reduce_dims

def render():
    st.subheader("🔀 Semantic Drift Explorer")
    st.write("Compare how the same token behaves in different contexts.")

    # Input sentences
    sentences = st.text_area("Enter multiple sentences (one per line)", 
        "The bank raised interest rates.\nThe river overflowed near the bank.\nShe sat on the bank and watched the ducks.")

    token_to_track = st.text_input("Token to track", "bank")
    method = st.selectbox("Projection method", ["pca", "tsne", "umap"])
    visualize = st.button("Visualize drift")

    if visualize and token_to_track and sentences.strip():
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
        model.eval()

        trajectories = []
        for i, sentence in enumerate(sentences.strip().splitlines()):
            inputs = tokenizer(sentence, return_tensors="pt")
            token_ids = inputs["input_ids"][0]
            tokens = tokenizer.convert_ids_to_tokens(token_ids)

            # Find all positions of the token
            positions = [j for j, tok in enumerate(tokens) if tok == token_to_track]
            if not positions:
                continue

            with torch.no_grad():
                outputs = model(**inputs)
            hidden_states = outputs.hidden_states[-1]  # last layer

            for pos in positions:
                embedding = hidden_states[0][pos].numpy()
                reduced = reduce_dims(np.array([embedding]), method=method)
                trajectories.append({
                    "points": reduced,
                    "label": f"'{token_to_track}' in: {sentence[:30]}..."
                })

        fig = plot_embedding_trajectories(
            trajectory_groups=[{
                "label": "Semantic Drift",
                "trajectories": trajectories
            }],
            title=f"Semantic Drift of '{token_to_track}' ({method.upper()})"
        )
        st.pyplot(fig)