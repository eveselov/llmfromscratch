from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

def reduce_dims(embeddings, method="pca", n_components=2):
    if method == "pca":
        reducer = PCA(n_components=n_components)
    elif method == "tsne":
        reducer = TSNE(n_components=n_components)
    elif method == "umap":
        reducer = umap.UMAP(n_components=n_components)
    return reducer.fit_transform(embeddings)