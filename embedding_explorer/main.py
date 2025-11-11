# CLI Entry Point
#
# A CLI (Command Line Inyterpreter) entry point lets you run your tool directly from the terminal like this:
# python main.py --model gpt2 --text "The quick brown fox"
# It’s a way to interact with your project without needing a notebook or GUI, 
# using command-line arguments to control behavior.

import argparse
from core import model_loader, embedding_extractor, projector, visualizer

def main():
    parser = argparse.ArgumentParser(description="Embedding Explorer CLI")
    parser.add_argument("--model", type=str, default="gpt2", help="Model name")
    parser.add_argument("--text", type=str, required=True, help="Input text")
    parser.add_argument("--layer", type=int, default=-1, help="Layer to extract from")
    parser.add_argument("--method", type=str, default="pca", choices=["pca", "tsne", "umap"], help="Projection method")
    args = parser.parse_args()

    # Run this once with offline=False to make sure that the model is chached. Switch to True afterwords.
    tokenizer, model = model_loader.ensure_model_cached(args.model, offline=True, device="cpu", verbose=Tue)
    embs = embedding_extractor.extract_embeddings(model, tokenizer, args.text, layer=args.layer)
    tokens = tokenizer.tokenize(args.text)
    reduced = projector.reduce_dims(embs.numpy(), method=args.method)
    visualizer.plot_embeddings(reduced, tokens)

if __name__ == "__main__":
    main()