import streamlit as st

# st.title("🧠 Embedding Explorer")
# st.text_input("Enter text")
# st.button("Visualize")

#----------------------------------

# from core import model_loader, embedding_extractor, projector, visualizer

# st.title("🧠 Embedding Explorer")

# model_name = st.selectbox("Choose a model", ["gpt2", "bert-base-uncased"])
# text = st.text_area("Enter text", "The quick brown fox jumps over the lazy dog")
# layer = st.slider("Layer", min_value=-1, max_value=12, value=-1)
# method = st.selectbox("Projection method", ["pca", "tsne", "umap"])

# if st.button("Visualize"):
#     tokenizer, model = model_loader.load_model(model_name)
#     embs = embedding_extractor.extract_embeddings(model, tokenizer, text, layer=layer)
#     tokens = tokenizer.tokenize(text)
#     reduced = projector.reduce_dims(embs.numpy(), method=method)
#     visualizer.plot_embeddings(reduced, tokens)
#     st.pyplot()

# 🧱 Extensibility Tips
# - Adding a new topic: Just create a new file in panels/, define a render() function, 
#   and add it to the radio() list and routing logic.
# - Deleting a topic: Remove the file and its entry in app.py.
# - Reordering topics: Change the order in the radio() list.
#
# 🧪 Optional Enhancements
# - Icons in sidebar: Use emojis for visual clarity (e.g., "📈 Layer Trajectory").
# - Expandable sections: Use st.expander() for advanced options.
# - Session state: Use st.session_state to persist user choices across panels.
# - Theme switching: Add a sidebar toggle for light/dark mode or projection method.

from panels import layer_trajectory, semantic_drift, hybrid_comparison, clustering, placeholder
from panels import contextual_drift, arithmetic, phrase_semantics, learning_trajectory

# import debugpy
# if "debugger_attached" not in st.session_state:
#     debugpy.listen(("localhost", 5678))
#     print("Waiting for debugger attach...")
#     debugpy.wait_for_client()
#     st.session_state.debugger_attached = True

st.set_page_config(page_title="Embedding Explorer", layout="wide")
st.title("🧠 Embedding Explorer Dashboard")

# Sidebar navigation
st.sidebar.header("🔍 Exploration Themes")
panel = st.sidebar.radio("Choose a topic:", [
    "Coming Soon",
    "Arithmetic",
    "Phrase Semantics",
    "Layer Trajectory",
    "Learning Trajectory",
    "Contextual Drift",
    "Semantic Drift",
    "Hybrid Comparison",
    "Clustering",
])

# Route to selected panel
if panel == "Arithmetic":
    arithmetic.render()
elif panel == "Phrase Semantics":
    phrase_semantics.render()
elif panel == "Layer Trajectory":
    layer_trajectory.render()
elif panel == "Learning Trajectory":
    learning_trajectory.render()
elif panel == "Semantic Drift":
    semantic_drift.render()
elif panel == "Hybrid Comparison":
    hybrid_comparison.render()
elif panel == "Clustering":
    clustering.render()
elif panel == "Contextual Drift":
    contextual_drift.render()
else:
    placeholder.render()