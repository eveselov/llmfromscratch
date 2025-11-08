import matplotlib.pyplot as plt

def plot_embeddings(reduced, tokens):
    plt.figure(figsize=(10, 8))
    for i, token in enumerate(tokens):
        x, y = reduced[i]
        plt.scatter(x, y)
        plt.text(x + 0.01, y + 0.01, token, fontsize=9)
    plt.title("Token Embeddings Visualization")
    plt.grid(True)
    plt.show()