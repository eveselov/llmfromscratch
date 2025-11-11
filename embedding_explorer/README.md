Embedding Explorer - README for Developers

### Dependencies

pip install streamlit
pip install scikit-learn

pip install umap-learn

    UMAP (Uniform Manifold Approximation and Projection) is a Python package for nonlinear dimensionality reduction and data visualization, especially useful for high-dimensional datasets.
    Here’s a deeper look at what UMAP offers and how it works:

    🧠 What UMAP Does
    - Dimensionality Reduction: UMAP reduces data from high-dimensional space (e.g., 1000 features) to lower dimensions (typically 2 or 3) while preserving the structure.
    - Visualization: It’s widely used to visualize complex datasets like word embeddings, image features, or gene expression data.
    - Clustering Aid: UMAP often reveals clusters and patterns that are hard to detect in raw high-dimensional data.

    ⚙️ How UMAP Works
    - Mathematical Foundations:
    - Assumes data lies on a Riemannian manifold.
    - Builds a fuzzy topological representation of the data.
    - Optimizes a low-dimensional embedding that preserves this structure.
    - Algorithm Steps:
    - Graph Construction: Builds a weighted k-nearest neighbor graph.
    - Fuzzy Simplification: Converts the graph into a fuzzy simplicial set.
    - Optimization: Uses stochastic gradient descent to find a low-dimensional layout that best matches the fuzzy structure.

pip install matplotlib seaborn

    Since I am working with Jupyter or want to visualize embeddings, I might also want these.

pip install ptvsd

    This is needed to allow debugging of Streamlit app.
    ```
    import ptvsd
    ptvsd.enable_attach(address=('localhost', 5678), redirect_output=True)
    print("Waiting for debugger attach")
    ptvsd.wait_for_attach()
    ```
pip install gensim

    This is needed for Hyprid_comparison panel

pip install tf-keras

    This is needed for arithmetic2 and phrase_semantics -  to avoid:
    ValueError: Your currently installed version of Keras is Keras 3, but this is not yet supported in Transformers. Please install the backwards-compatible tf-keras package with `pip install tf-keras`.

pip install streamlit torch numpy plotly gensim scikit-learn sentence-transformers
    
    These used in Claude implementation of Arithmetic panel

### How to Run the project

Run in the browser: 
   >cd embedding_explorer
   >streamlit run app.py

Run from command line:
   >python main.py --model gpt2 --text "The quick brown fox"
