# For hybrid_comparison.py, make sure you have a GloVe file (e.g., glove.6B.300d.txt)
# in your project directory.

import streamlit as st
import numpy as np
from transformers import GPT2Tokenizer, GPT2Model
from gensim.models import KeyedVectors
from core.plot_embeddings import plot_embedding_trajectories
from core.projector import reduce_dims

def render():
    st.subheader("🔗 Hybrid Embedding Comparison")
    st.write("Compare static embeddings (e.g., GloVe) with GPT-2 contextual embeddings.")

    tokens_to_compare = st.text_input("Enter tokens (comma-separated)", "king,queen,man,woman")
    method = st.selectbox("Projection method", ["pca", "tsne", "umap"])
    visualize = st.button("Compare embeddings")

    if visualize and tokens_to_compare:
        tokens = [tok.strip() for tok in tokens_to_compare.split(",")]

        # Load static embeddings (GloVe)
        glove = KeyedVectors.load_word2vec_format("glove.6B.300d.txt", binary=False, no_header=True)

        # Load GPT-2
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
        model.eval()

        static_embeds, contextual_embeds = [], []
        for token in tokens:
            if token in glove:
                static_embeds.append(glove[token])
            else:
                static_embeds.append(np.zeros(glove.vector_size))

            inputs = tokenizer(token, return_tensors="pt")
            with torch.no_grad():
                outputs = model(**inputs)
            contextual_embeds.append(outputs.last_hidden_state[0][0].numpy())

        reduced_static = reduce_dims(np.array(static_embeds), method=method)
        reduced_contextual = reduce_dims(np.array(contextual_embeds), method=method)

        trajectories = []
        for i, token in enumerate(tokens):
            trajectories.append({
                "points": np.array([reduced_static[i]]),
                "label": f"{token} (GloVe)",
                "style": ":"
            })
            trajectories.append({
                "points": np.array([reduced_contextual[i]]),
                "label": f"{token} (GPT-2)",
                "style": "-"
            })

        fig = plot_embedding_trajectories(
            trajectory_groups=[{
                "label": "Hybrid Comparison",
                "trajectories": trajectories
            }],
            title=f"Static vs Contextual Embeddings ({method.upper()})"
        )
        st.pyplot(fig)