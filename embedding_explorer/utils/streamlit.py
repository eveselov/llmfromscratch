import streamlit as st
from core import model_loader, embedding_extractor, projector, visualizer

st.title("Embedding Explorer")

model_name = st.selectbox("Choose a model", ["gpt2", "bert-base-uncased"])
text = st.text_input("Enter text", "The quick brown fox jumps over the lazy dog")
layer = st.slider("Layer", min_value=-1, max_value=12, value=-1)
method = st.selectbox("Projection method", ["pca", "tsne", "umap"])

if st.button("Visualize"):
    tokenizer, model = model_loader.load_model(model_name)
    embs = embedding_extractor.extract_embeddings(model, tokenizer, text, layer=layer)
    tokens = tokenizer.tokenize(text)
    reduced = projector.reduce_dims(embs.numpy(), method=method)
    visualizer.plot_embeddings(reduced, tokens)
    st.pyplot()