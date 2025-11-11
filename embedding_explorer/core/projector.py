import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import umap

def reduce_dims(embeddings, method="pca", n_components=2):
    if method == "pca":
        reducer = PCA(n_components=n_components)
    elif method == "tsne":
        reducer = TSNE(n_components=n_components)
    elif method == "umap":
        reducer = umap.UMAP(n_components=n_components)
    return reducer.fit_transform(embeddings)

def interpret_pca_components(X, vocab, n_components=2, top_k=10, verbose=False):
    """
    Approximates the “semantic meaning” of each principal component by finding 
    which word embeddings are most aligned with that component. 
    This gives you a sense of what semantic axis the component represents 
    (e.g., gender, royalty, activity).
  
    Returns a list of lists of top-k words most aligned with each principal component.
    - List of lists: [[top words for PC-1], [top words for PC-2], ...]

    Parameters:
    - X: np.ndarray of shape [num_words, embedding_dim]
    - vocab: list of strings, one per row in X
    - n_components: number of principal components to interpret
    - top_k: number of top words to return per component
    - verbose: prints resulted similarities for debugging purposes
    """
    assert(X.shape[0] == len(vocab)), "words length must match number or rows in X"

    pca = PCA(n_components=n_components)
    pca.fit(X)

    # Get embeddings that represent each of principle components (in the same embedding space)
    components = pca.components_  # shape [n_components, embedding_dim]

    results = []
    for i in range(n_components):
        pc = components[i]

        # Compute similarities of each of words in X with each of components
        # Cosine similarity is a measure of how similar two vectors are — based on the angle between them, 
        # not their magnitude. It’s widely used in NLP and embedding analysis because it captures 
        # directional similarity, which is often more meaningful than raw distance.
        # 🧠 Intuition: “How aligned are these two vectors?”
        # Imagine two arrows pointing in space:
        # - If they point in the same direction, cosine similarity is 1.
        # - If they’re orthogonal (90° apart), similarity is 0.
        # - If they point in opposite directions, similarity is -1.
        # 📚 Why It’s Useful for Embeddings
        # - Embeddings are often normalized or compared by direction.
        # - Cosine similarity ignores magnitude, focusing on semantic alignment.
        # - It’s robust to scaling and works well in high-dimensional spaces.
        # In the call below we compare two sets of embeddings:
        # - first is a single-row array representing embedding a specific i-th component.
        # - second is an array representing embeddingd for each of the words
        # Return value of this call is a single-row matrix, in which the row is a set of similarities
        # between the given i-th component and the appropriate word embedding
        sims = cosine_similarity([pc], X) # shape [1, num_words]
        # Extract a vector of similarities between the i-th component and each of the words
        sims = sims[0]  # shape [num_words]

        # Get the indices of the top-k highest values in a NumPy array sims
        # np.argcort - Returns the indices that would sort sims in ascending order
        # [-top_k::] - Slices the last top_k indices, which correspond to the largest values
        # [::-1]     - Reverses the slice to get descending order
        top_indices = np.argsort(sims)[-top_k:][::-1]

        # Build a list of words corresponding to these indices
        top_words = [vocab[idx] for idx in top_indices]
        results.append(top_words)

        if verbose:
            print(f"\nTop {top_k} words for PC-{i+1}:")
            for idx in top_indices:
                print(f"{vocab[idx]:<15}  similarity: {sims[idx]:.4f}")        

    # Return word interpretation of the principle components
    return results
