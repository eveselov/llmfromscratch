import streamlit as st
import torch
from transformers import GPT2Tokenizer, GPT2Model
import numpy as np
from sklearn.cluster import KMeans
from core.plot_embeddings import plot_embedding_trajectories
from core.projector import reduce_dims

def render():
    st.subheader("🧬 Token Clustering Explorer")
    st.write("Cluster token embeddings from a sentence to reveal latent semantic structure.")

    text = st.text_input("Enter text", "The quick brown fox jumps over the lazy dog and the clever cat sleeps nearby.")
    num_clusters = st.slider("Number of clusters", 2, 10, 3)
    method = st.selectbox("Projection method", ["pca", "tsne", "umap"])
    visualize = st.button("Visualize clusters")

    if visualize:
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
        model.eval()

        inputs = tokenizer(text, return_tensors="pt")
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        with torch.no_grad():
            outputs = model(**inputs)
        hidden_states = outputs.hidden_states[-1][0]  # [seq_len, hidden_dim]

        embeddings = hidden_states.numpy()
        reduced = reduce_dims(embeddings, method=method)
        kmeans = KMeans(n_clusters=num_clusters, n_init=10).fit(reduced)
        labels = kmeans.labels_

        trajectories = []
        for i, (point, label) in enumerate(zip(reduced, labels)):
            trajectories.append({
                "points": np.array([point]),
                "label": f"{tokens[i]} (cluster {label})"
            })

        fig = plot_embedding_trajectories(
            trajectory_groups=[{
                "label": "Token Clusters",
                "trajectories": trajectories
            }],
            title=f"Token Clustering ({method.upper()})"
        )
        st.pyplot(fig)