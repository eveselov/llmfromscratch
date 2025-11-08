# 🧭 Embedding Explorer

**Embedding Explorer** is a modular, developer-friendly toolkit for visualizing and interpreting token embeddings from transformer models. Built for researchers, engineers, and curious minds, it bridges deep model introspection with intuitive UI and CLI workflows.

---

## 🚀 Features

- 🔍 **Layer-wise Embedding Extraction**  
  Seamlessly extract token embeddings from any layer of HuggingFace models like GPT-2.

- 🧠 **Dynamic Freezing & Optimizer Analysis**  
  Freeze layers based on optimizer step magnitudes to accelerate training and study learning dynamics.

- 📉 **Dimensionality Reduction & Clustering**  
  Visualize embeddings with UMAP, PCA, or t-SNE. Explore semantic neighborhoods and vector arithmetic.

- 🧰 **Modular PyTorch Helpers**  
  Reusable utilities for embedding extraction, projection, and dynamic layer control.

- 🖥️ **Streamlit UI + CLI**  
  Choose your interface: interactive Streamlit dashboards or scriptable CLI for automation.

- 🔄 **Model-Agnostic Design**  
  Works with any HuggingFace-compatible transformer model.

---

## 📦 Installation

```bash
pip install -e .
```

Or clone and install locally:

```bash
git clone https://github.com/yourname/embedding-explorer.git
cd embedding-explorer
pip install -r requirements.txt
```

---

## 🧪 Quickstart

```python
from embedding_explorer import extract_embeddings, project_embeddings
from transformers import GPT2Tokenizer, GPT2Model

model = GPT2Model.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

tokens = tokenizer("The quick brown fox", return_tensors="pt")
embeddings = extract_embeddings(model, tokens, layer=5)
projected = project_embeddings(embeddings, method="umap")
```

Or launch the UI:

```bash
streamlit run app.py
```

---

## 📊 Example Use Cases

- Visualize semantic drift across layers
- Compare embeddings before and after fine-tuning
- Explore vector arithmetic (e.g., "king - man + woman")
- Cluster tokens by part-of-speech or semantic role
- Analyze optimizer dynamics for layer freezing

---

## 🧩 Roadmap

- [ ] Cross-model embedding comparison
- [ ] Interactive vector arithmetic explorer
- [ ] Metadata overlays (POS tags, frequency bins)
- [ ] Support for static embeddings (GloVe, FastText)
- [ ] Exportable plots and embedding snapshots

---

## 🤝 Contributing

We welcome contributions! Whether it's a bug fix, new feature, or visualization idea—open a PR or start a discussion.

---

## 📜 License

MIT License


