# A comprehensive embedding arithmetic panel (Created by Claude)
# Here are the key features:
# - Three Demonstration Modes:
#    - Classic Examples: Pre-loaded famous examples (king-man+woman, Paris-France+Italy, etc.)
#    - Custom Arithmetic: Build your own equations with any words
#    - Analogy Solver: "A is to B as C is to ?" format
# - Visualizations:
#    - 3D scatter plot using PCA to project high-dimensional embeddings into 3D space
#    - Similarity heatmap showing cosine similarities between all words
#    - Progress bars for intuitive similarity scores
#    - Vector magnitudes to show embedding properties
# - Interactive Features:
#    - Top 10 nearest words with similarity scores  
#    - Real-time computation
#    - Error handling for words not in vocabulary
#    - Clean, educational layout
# 📦 Required Dependencies:
# bashpip install streamlit torch numpy plotly gensim scikit-learn

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from typing import List, Tuple
import gensim.downloader as api
from core.projector import interpret_pca_components

# Cache the word vectors to avoid reloading
@st.cache_resource
def load_word_vectors():
    """Load pre-trained word vectors (using Word2Vec for demo)"""
    st.info("Loading word embeddings... (this may take a moment on first run)")
    # Using a smaller model for faster loading. 
    # Options: 'glove-wiki-gigaword-50', 'word2vec-google-news-300'
    model = api.load('glove-wiki-gigaword-100')

    print("Model loaded and cached. Local location for model caching:", api.BASE_DIR)
    print("Vocabulary size:", len(model.index_to_key))
    print("Embeddings shape:", model.vectors.shape)
    return model

def find_nearest_words(vector: np.ndarray, model, top_k: int = 5, exclude: List[str] = None) -> List[Tuple[str, float]]:
    """Find nearest words to a given vector"""
    if exclude is None:
        exclude = []
    
    # Find similar words
    similar = model.similar_by_vector(vector, topn=top_k + len(exclude))
    
    # Filter out excluded words
    results = [(word, float(sim)) for word, sim in similar if word.lower() not in [e.lower() for e in exclude]]
    return results[:top_k]

def plot_vectors_3d(words: List[str], vectors: np.ndarray, result_word: str = None, result_vector: np.ndarray = None, vocab: List[str] = None, vocab_embeddings: np.ndarray = None):
    """Create 3D visualization of word vectors (using PCA for dimensionality reduction)"""
    from sklearn.decomposition import PCA
    
    # Combine all vectors for PCA
    all_vectors = vectors
    all_words = words

    # Add embedding vector of the result (if present) at the end of all_vectors
    if result_vector is not None:
        # reshape the vector to a row (1 × N shape). -1 means “infer the correct number of columns.”
        # So it adds this new row to the bottom of all_vectors
        all_vectors = np.vstack([all_vectors, result_vector.reshape(1, -1)])
        # Add the correcponding word to the list of words
        all_words = all_words + [result_word if result_word else "RESULT"]
    
    # Reduce to 3D
    pca = PCA(n_components=3)
    # The parameter of pca.fit_transform() must be a 2D array-like structure 
    # of shape [n_samples, n_features], representing a collection of vectors.
    vectors_3d = pca.fit_transform(all_vectors)

    # Identify the component dimensions
    xaxis_title="PC1",
    yaxis_title="PC2",
    zaxis_title="PC3",
    if vocab is not None and vocab_embeddings is not None:
        # Turns out that this attempt is meaningless:
        # PCA computed from a small set of 3 vectors does not have any
        # semantical meaning, it;s just a random 3D space that
        # can be used for viewing RELATIVE positions between the input words.
        # The huge size of full vocabulary will be dominating the PCA
        # which will result in PCA labels not even dependent on input words.
        component_labels = interpret_pca_components(vocab_embeddings, vocab, n_components=3, top_k=2, verbose=False)
        print("Component labels:", component_labels)
        xaxis_title = "PC1: " + ("+".join(component_labels[0]))
        yaxis_title = "PC2: " + ("+".join(component_labels[1]))
        zaxis_title = "PC3: " + ("+".join(component_labels[2]))
    
    # Create plot
    fig = go.Figure()
    
    # Plot input words
    n_inputs = len(words)
    fig.add_trace(go.Scatter3d(
        x=vectors_3d[:n_inputs, 0],
        y=vectors_3d[:n_inputs, 1],
        z=vectors_3d[:n_inputs, 2],
        mode='markers+text',
        marker=dict(size=10, color='lightblue'),
        text=words,
        textposition='top center',
        name='Input Words',
        textfont=dict(size=12, color='blue')
    ))
    
    # Plot result if provided
    if result_vector is not None:
        fig.add_trace(go.Scatter3d(
            x=[vectors_3d[-1, 0]],
            y=[vectors_3d[-1, 1]],
            z=[vectors_3d[-1, 2]],
            mode='markers+text',
            marker=dict(size=15, color='red', symbol='diamond'),
            text=[all_words[-1]],
            textposition='top center',
            name='Result',
            textfont=dict(size=14, color='red', family='Arial Black')
        ))
        
        # Draw arrow from centroid of inputs to result
        centroid = vectors_3d[:n_inputs].mean(axis=0)
        fig.add_trace(go.Scatter3d(
            x=[centroid[0], vectors_3d[-1, 0]],
            y=[centroid[1], vectors_3d[-1, 1]],
            z=[centroid[2], vectors_3d[-1, 2]],
            mode='lines',
            line=dict(color='red', width=4),
            name='Arithmetic Result',
            showlegend=False
        ))
    
    fig.update_layout(
        title="Word Vectors in 3D Space (PCA projection)",
        scene=dict(
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            zaxis_title=zaxis_title,
        ),
        height=500,
        showlegend=True
    )
    
    return fig

def embedding_arithmetic_panel():
    """Main panel for demonstrating embedding arithmetic"""
    
    st.header("🧮 Embedding Arithmetic")
    st.markdown("""
    Explore how word embeddings capture semantic relationships through vector arithmetic.
    Classic examples: **king - man + woman ≈ queen** or **Paris - France + Italy ≈ Rome**
    """)
    
    # Load word vectors
    model = load_word_vectors()
    
    # Create two columns for different modes
    mode = st.radio(
        "Choose demonstration mode:",
        ["Classic Examples", "Custom Arithmetic", "Analogy Solver"],
        horizontal=True
    )
    
    if mode == "Classic Examples":
        st.subheader("📚 Classic Embedding Arithmetic Examples")
        
        examples = {
            "King - Man + Woman": (["king", "man", "woman"], [1, -1, 1]),
            "Paris - France + Italy": (["paris", "france", "italy"], [1, -1, 1]),
            "Swimming - Swim + Run": (["swimming", "swim", "run"], [1, -1, 1]),
            "Bigger - Big + Small": (["bigger", "big", "small"], [1, -1, 1]),
        }
        
        selected = st.selectbox("Select an example:", list(examples.keys()))
        words, coeffs = examples[selected]
        
    elif mode == "Custom Arithmetic":
        st.subheader("🎨 Build Your Own Equation")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            word1 = st.text_input("First word:", "king").lower()
            coef1 = st.selectbox("Operation:", ["+", "-"], key="op1")
        
        with col2:
            word2 = st.text_input("Second word:", "man").lower()
            coef2 = st.selectbox("Operation:", ["+", "-"], key="op2")
        
        with col3:
            word3 = st.text_input("Third word:", "woman").lower()
        
        words = [word1, word2, word3]
        coeffs = [1, -1 if coef1 == "-" else 1, -1 if coef2 == "-" else 1]
        
    else:  # Analogy Solver
        st.subheader("🔍 Analogy Solver: A is to B as C is to ?")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            word_a = st.text_input("A:", "king").lower()
        with col2:
            word_b = st.text_input("B:", "man").lower()
        with col3:
            word_c = st.text_input("C:", "woman").lower()
        
        st.markdown(f"**{word_a}** is to **{word_b}** as **{word_c}** is to **?**")
        words = [word_b, word_a, word_c]
        coeffs = [-1, 1, 1]  # B - A + C
    
    # Compute arithmetic
    if st.button("🚀 Compute", type="primary", use_container_width=True):
        try:
            # Check if all words exist
            missing = [w for w in words if w not in model.key_to_index]
            if missing:
                st.error(f"Words not found in vocabulary: {', '.join(missing)}")
                st.info("Try common English words like: king, queen, man, woman, paris, france, etc.")
                return
            
            # Get vectors
            vectors = np.array([model[word] for word in words])
            
            # Compute result vector
            result_vector = sum(coef * vec for coef, vec in zip(coeffs, vectors))
            result_vector = result_vector / np.linalg.norm(result_vector)  # Normalize
            
            # Find nearest words
            nearest = find_nearest_words(result_vector, model, top_k=10, exclude=words)
            
            # Display results
            st.success("✅ Computation complete!")
            
            # Show the equation
            equation_parts = []
            for word, coef in zip(words, coeffs):
                if coef == 1:
                    equation_parts.append(f"**{word}**")
                else:
                    equation_parts.append(f"- **{word}**")
            
            equation = " ".join(equation_parts[0:1] + [f"{p}" for p in equation_parts[1:]])
            st.markdown(f"### {equation} ≈")
            
            # Display top results
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("#### 🎯 Top 10 Nearest Words")
                for i, (word, similarity) in enumerate(nearest, 1):
                    # Create progress bar for similarity
                    st.metric(
                        label=f"{i}. {word}",
                        value=f"{similarity:.4f}",
                        delta=None
                    )
                    st.progress(float(similarity))
            
            with col2:
                st.markdown("#### 📊 Vector Magnitudes")
                for word, vec in zip(words, vectors):
                    magnitude = np.linalg.norm(vec)
                    st.metric(label=word, value=f"{magnitude:.4f}")
                
                result_mag = np.linalg.norm(result_vector)
                st.metric(label="Result", value=f"{result_mag:.4f}", delta=None)
            
            # 3D Visualization
            st.markdown("#### 🎨 3D Visualization")
            fig = plot_vectors_3d(words, vectors, nearest[0][0], result_vector, vocab=model.index_to_key, vocab_embeddings=model.vectors)
            st.plotly_chart(fig, use_container_width=True)
            
            # Cosine similarities
            with st.expander("📐 Detailed Similarity Scores"):
                st.markdown("**Cosine Similarity Matrix**")
                
                # Include result in similarity matrix
                all_words_display = words + [f"**{nearest[0][0]}** (result)"]
                all_vectors_display = np.vstack([vectors, result_vector.reshape(1, -1)])
                
                # Compute similarity matrix
                n = len(all_vectors_display)
                sim_matrix = np.zeros((n, n))
                for i in range(n):
                    for j in range(n):
                        sim_matrix[i, j] = np.dot(all_vectors_display[i], all_vectors_display[j]) / (
                            np.linalg.norm(all_vectors_display[i]) * np.linalg.norm(all_vectors_display[j])
                        )
                
                # Display as heatmap
                fig_heat = go.Figure(data=go.Heatmap(
                    z=sim_matrix,
                    x=all_words_display,
                    y=all_words_display,
                    colorscale='RdBu',
                    zmid=0,
                    text=np.round(sim_matrix, 3),
                    texttemplate='%{text}',
                    textfont={"size": 10},
                ))
                fig_heat.update_layout(
                    title="Cosine Similarity Between Words",
                    height=400
                )
                st.plotly_chart(fig_heat, use_container_width=True)
                
        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.info("Make sure you're using common English words that exist in the vocabulary.")

def render():
    embedding_arithmetic_panel()