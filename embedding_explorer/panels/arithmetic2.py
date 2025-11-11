import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
from typing import List, Tuple
import gensim.downloader as api
from sentence_transformers import SentenceTransformer
import time

# Cache the word vectors to avoid reloading
@st.cache_resource
def load_word_vectors():
    """Load pre-trained word vectors (using Word2Vec for demo)"""
    st.info("Loading word embeddings... (this may take a moment on first run)")
    model = api.load('glove-wiki-gigaword-100')
    return model

@st.cache_resource
def load_sentence_model():
    """Load sentence transformer model"""
    return SentenceTransformer('all-MiniLM-L6-v2')

def find_nearest_words(vector: np.ndarray, model, top_k: int = 5, exclude: List[str] = None) -> List[Tuple[str, float]]:
    """Find nearest words to a given vector"""
    if exclude is None:
        exclude = []
    
    similar = model.similar_by_vector(vector, topn=top_k + len(exclude))
    results = [(word, float(sim)) for word, sim in similar if word.lower() not in [e.lower() for e in exclude]]
    return results[:top_k]

def create_animated_arithmetic_plot(words: List[str], vectors: np.ndarray, coeffs: List[float], result_vector: np.ndarray, result_word: str):
    """Create animated visualization of vector arithmetic step by step"""
    from sklearn.decomposition import PCA
    
    # Prepare all vectors for PCA
    all_vectors = np.vstack([vectors, result_vector.reshape(1, -1)])
    pca = PCA(n_components=3)
    vectors_3d = pca.fit_transform(all_vectors)
    
    # Create frames for animation
    frames = []
    
    # Frame 0: Show all input vectors
    frame_data = [
        go.Scatter3d(
            x=vectors_3d[:-1, 0],
            y=vectors_3d[:-1, 1],
            z=vectors_3d[:-1, 2],
            mode='markers+text',
            marker=dict(size=10, color='lightblue'),
            text=words,
            textposition='top center',
            name='Input Words',
            textfont=dict(size=12)
        )
    ]
    frames.append(go.Frame(data=frame_data, name="step0"))
    
    # Build cumulative vector step by step
    cumulative = np.zeros_like(vectors[0])
    origin = pca.transform(cumulative.reshape(1, -1))[0]
    
    for i, (word, vec, coef) in enumerate(zip(words, vectors, coeffs)):
        prev_cumulative = cumulative.copy()
        cumulative += coef * vec
        
        # Transform to 3D
        prev_3d = pca.transform(prev_cumulative.reshape(1, -1))[0]
        curr_3d = pca.transform(cumulative.reshape(1, -1))[0]
        
        # Create frame showing this step
        frame_data = [
            # Input words
            go.Scatter3d(
                x=vectors_3d[:-1, 0],
                y=vectors_3d[:-1, 1],
                z=vectors_3d[:-1, 2],
                mode='markers+text',
                marker=dict(size=10, color='lightblue', opacity=0.3),
                text=words,
                textposition='top center',
                textfont=dict(size=10),
                showlegend=False
            ),
            # Current word highlighted
            go.Scatter3d(
                x=[vectors_3d[i, 0]],
                y=[vectors_3d[i, 1]],
                z=[vectors_3d[i, 2]],
                mode='markers+text',
                marker=dict(size=15, color='yellow'),
                text=[f"{'+' if coef > 0 else '-'}{word}"],
                textposition='top center',
                textfont=dict(size=14, color='orange'),
                showlegend=False
            ),
            # Arrow showing addition
            go.Scatter3d(
                x=[prev_3d[0], curr_3d[0]],
                y=[prev_3d[1], curr_3d[1]],
                z=[prev_3d[2], curr_3d[2]],
                mode='lines+markers',
                line=dict(color='orange', width=6),
                marker=dict(size=8, color='orange'),
                showlegend=False
            ),
            # Cumulative result so far
            go.Scatter3d(
                x=[curr_3d[0]],
                y=[curr_3d[1]],
                z=[curr_3d[2]],
                mode='markers+text',
                marker=dict(size=12, color='green'),
                text=['Running Sum'],
                textposition='bottom center',
                textfont=dict(size=11),
                showlegend=False
            )
        ]
        frames.append(go.Frame(data=frame_data, name=f"step{i+1}"))
    
    # Final frame: show result
    final_3d = vectors_3d[-1]
    frame_data = [
        go.Scatter3d(
            x=vectors_3d[:-1, 0],
            y=vectors_3d[:-1, 1],
            z=vectors_3d[:-1, 2],
            mode='markers+text',
            marker=dict(size=8, color='lightblue', opacity=0.3),
            text=words,
            textposition='top center',
            textfont=dict(size=10),
            showlegend=False
        ),
        go.Scatter3d(
            x=[final_3d[0]],
            y=[final_3d[1]],
            z=[final_3d[2]],
            mode='markers+text',
            marker=dict(size=20, color='red', symbol='diamond'),
            text=[f'≈ {result_word}'],
            textposition='top center',
            textfont=dict(size=16, color='red', family='Arial Black'),
            showlegend=False
        )
    ]
    frames.append(go.Frame(data=frame_data, name="final"))
    
    # Create figure with first frame
    fig = go.Figure(
        data=frames[0].data,
        frames=frames,
        layout=go.Layout(
            title="Vector Arithmetic Animation",
            scene=dict(
                xaxis_title="PC1",
                yaxis_title="PC2",
                zaxis_title="PC3",
            ),
            updatemenus=[{
                "type": "buttons",
                "showactive": False,
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [None, {
                            "frame": {"duration": 1000, "redraw": True},
                            "fromcurrent": True,
                            "mode": "immediate",
                            "transition": {"duration": 500}
                        }]
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [[None], {
                            "frame": {"duration": 0, "redraw": False},
                            "mode": "immediate",
                            "transition": {"duration": 0}
                        }]
                    }
                ],
                "x": 0.1,
                "y": 1.15
            }],
            sliders=[{
                "active": 0,
                "steps": [
                    {
                        "args": [[f.name], {
                            "frame": {"duration": 0, "redraw": True},
                            "mode": "immediate",
                            "transition": {"duration": 0}
                        }],
                        "label": f.name,
                        "method": "animate"
                    }
                    for f in frames
                ],
                "x": 0.1,
                "y": 0,
                "len": 0.9
            }],
            height=600
        )
    )
    
    return fig

def plot_vectors_3d(words: List[str], vectors: np.ndarray, result_word: str = None, result_vector: np.ndarray = None):
    """Create 3D visualization of word vectors (using PCA for dimensionality reduction)"""
    from sklearn.decomposition import PCA
    
    all_vectors = vectors
    all_words = words
    
    if result_vector is not None:
        all_vectors = np.vstack([all_vectors, result_vector.reshape(1, -1)])
        all_words = all_words + [result_word if result_word else "RESULT"]
    
    pca = PCA(n_components=3)
    vectors_3d = pca.fit_transform(all_vectors)
    
    fig = go.Figure()
    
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
            xaxis_title="PC1",
            yaxis_title="PC2",
            zaxis_title="PC3",
        ),
        height=500,
        showlegend=True
    )
    
    return fig

def compare_with_random(words: List[str], vectors: np.ndarray, result_vector: np.ndarray, model, nearest: List[Tuple[str, float]]):
    """Compare trained embeddings with random embeddings"""
    st.markdown("### 🎲 Comparison: Trained vs Random Embeddings")
    
    # Generate random embeddings with same dimensionality
    random_vectors = np.random.randn(*vectors.shape)
    random_vectors = random_vectors / np.linalg.norm(random_vectors, axis=1, keepdims=True)
    
    # Compute random result
    random_result = sum(coef * vec for coef, vec in zip(st.session_state.get('coeffs', [1, -1, 1]), random_vectors))
    random_result = random_result / np.linalg.norm(random_result)
    
    # Find nearest to random result
    random_nearest = find_nearest_words(random_result, model, top_k=5, exclude=words)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### ✅ Trained Embeddings")
        st.success("Meaningful semantic relationships!")
        for i, (word, sim) in enumerate(nearest[:5], 1):
            st.write(f"{i}. **{word}** (similarity: {sim:.4f})")
    
    with col2:
        st.markdown("#### ❌ Random Embeddings")
        st.error("No semantic meaning - just noise!")
        for i, (word, sim) in enumerate(random_nearest, 1):
            st.write(f"{i}. **{word}** (similarity: {sim:.4f})")
    
    # Show similarity distributions
    st.markdown("#### 📊 Similarity Score Distributions")
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Trained',
        x=[w for w, _ in nearest[:5]],
        y=[s for _, s in nearest[:5]],
        marker_color='lightblue'
    ))
    fig.add_trace(go.Bar(
        name='Random',
        x=[w for w, _ in random_nearest],
        y=[s for _, s in random_nearest],
        marker_color='lightcoral'
    ))
    
    fig.update_layout(
        barmode='group',
        title="Top 5 Results: Trained vs Random Embeddings",
        xaxis_title="Words",
        yaxis_title="Cosine Similarity",
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("💡 **Key Insight**: Trained embeddings capture semantic relationships, while random vectors produce meaningless results. This shows that embeddings learn from data!")

def sentence_embedding_demo():
    """Demonstrate sentence embeddings and compare with word embeddings"""
    st.markdown("### 📝 Sentence Embeddings vs Word Embeddings")
    
    sentence_model = load_sentence_model()
    word_model = load_word_vectors()
    
    st.markdown("""
    Compare how individual words are embedded vs. how entire sentences are embedded.
    Sentence embeddings capture context and meaning of the entire phrase.
    """)
    
    # Input sentences
    col1, col2 = st.columns(2)
    with col1:
        sentence1 = st.text_input("First sentence:", "The bank by the river")
    with col2:
        sentence2 = st.text_input("Second sentence:", "The financial bank")
    
    if st.button("Compare Embeddings", type="primary"):
        # Get sentence embeddings
        sent_emb1 = sentence_model.encode(sentence1)
        sent_emb2 = sentence_model.encode(sentence2)
        
        # Compute sentence similarity
        sent_similarity = np.dot(sent_emb1, sent_emb2) / (np.linalg.norm(sent_emb1) * np.linalg.norm(sent_emb2))
        
        # Get word embeddings for "bank"
        try:
            bank_word_emb = word_model['bank']
            
            # Average word embeddings for sentences (simple baseline)
            words1 = [w.lower() for w in sentence1.split() if w.lower() in word_model]
            words2 = [w.lower() for w in sentence2.split() if w.lower() in word_model]
            
            if words1 and words2:
                avg_emb1 = np.mean([word_model[w] for w in words1], axis=0)
                avg_emb2 = np.mean([word_model[w] for w in words2], axis=0)
                
                avg_similarity = np.dot(avg_emb1, avg_emb2) / (np.linalg.norm(avg_emb1) * np.linalg.norm(avg_emb2))
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "🎯 Sentence Embedding Similarity",
                        f"{sent_similarity:.4f}",
                        help="Context-aware similarity"
                    )
                
                with col2:
                    st.metric(
                        "📊 Averaged Word Embeddings",
                        f"{avg_similarity:.4f}",
                        help="Simple word average (no context)"
                    )
                
                with col3:
                    delta = sent_similarity - avg_similarity
                    st.metric(
                        "Δ Difference",
                        f"{delta:.4f}",
                        delta=f"{delta:.4f}",
                        help="Positive means sentence embeddings better capture meaning"
                    )
                
                st.success("✅ Sentence embeddings understand that 'bank' has different meanings in context!")
                
                # Visualize embedding spaces
                st.markdown("#### 🎨 Embedding Comparison")
                
                # Create comparison visualization
                from sklearn.decomposition import PCA
                
                # Combine all embeddings
                all_embeddings = []
                labels = []
                
                # Add sentence embeddings
                all_embeddings.append(sent_emb1)
                labels.append(f"Sentence: '{sentence1}'")
                all_embeddings.append(sent_emb2)
                labels.append(f"Sentence: '{sentence2}'")
                
                # Add averaged word embeddings
                all_embeddings.append(avg_emb1)
                labels.append(f"Avg Words: '{sentence1}'")
                all_embeddings.append(avg_emb2)
                labels.append(f"Avg Words: '{sentence2}'")
                
                # PCA to 2D
                embeddings_array = np.array(all_embeddings)
                pca = PCA(n_components=2)
                embeddings_2d = pca.fit_transform(embeddings_array)
                
                fig = go.Figure()
                
                # Sentence embeddings
                fig.add_trace(go.Scatter(
                    x=embeddings_2d[:2, 0],
                    y=embeddings_2d[:2, 1],
                    mode='markers+text',
                    marker=dict(size=15, color='blue', symbol='circle'),
                    text=['Sent 1', 'Sent 2'],
                    textposition='top center',
                    name='Sentence Embeddings',
                    textfont=dict(size=12)
                ))
                
                # Word average embeddings
                fig.add_trace(go.Scatter(
                    x=embeddings_2d[2:, 0],
                    y=embeddings_2d[2:, 1],
                    mode='markers+text',
                    marker=dict(size=15, color='red', symbol='square'),
                    text=['Avg 1', 'Avg 2'],
                    textposition='bottom center',
                    name='Averaged Word Embeddings',
                    textfont=dict(size=12)
                ))
                
                # Draw lines connecting corresponding sentences
                for i in range(2):
                    fig.add_trace(go.Scatter(
                        x=[embeddings_2d[i, 0], embeddings_2d[i+2, 0]],
                        y=[embeddings_2d[i, 1], embeddings_2d[i+2, 1]],
                        mode='lines',
                        line=dict(color='gray', dash='dash', width=1),
                        showlegend=False
                    ))
                
                fig.update_layout(
                    title="Sentence vs Averaged Word Embeddings (2D PCA)",
                    xaxis_title="PC1",
                    yaxis_title="PC2",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("🔍 See embedding dimensions"):
                    st.write(f"**Sentence embedding size**: {len(sent_emb1)} dimensions")
                    st.write(f"**Word embedding size**: {len(bank_word_emb)} dimensions")
                    st.write(f"First 10 dimensions of sentence 1: {sent_emb1[:10]}")
                    
        except KeyError as e:
            st.error(f"Some words not in vocabulary: {e}")

def embedding_arithmetic_panel():
    """Main panel for demonstrating embedding arithmetic"""
    
    st.header("🧮 Embedding Arithmetic & Visualization")
    st.markdown("""
    Explore how word embeddings capture semantic relationships through vector arithmetic.
    Classic examples: **king - man + woman ≈ queen** or **Paris - France + Italy ≈ Rome**
    """)
    
    # Load word vectors
    model = load_word_vectors()
    
    # Create tabs for different features
    tab1, tab2, tab3 = st.tabs(["📐 Vector Arithmetic", "📝 Sentence Embeddings", "🎲 Trained vs Random"])
    
    with tab1:
        # Mode selection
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
                "Walking - Walk + Swim": (["walking", "walk", "swim"], [1, -1, 1]),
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
        
        # Store in session state for other tabs
        st.session_state['words'] = words
        st.session_state['coeffs'] = coeffs
        
        # Visualization options
        show_animation = st.checkbox("🎬 Show Animated Vector Arithmetic", value=True)
        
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
                result_vector = result_vector / np.linalg.norm(result_vector)
                
                # Find nearest words
                nearest = find_nearest_words(result_vector, model, top_k=10, exclude=words)
                
                # Store in session state
                st.session_state['vectors'] = vectors
                st.session_state['result_vector'] = result_vector
                st.session_state['nearest'] = nearest
                
                # Display results
                st.success("✅ Computation complete!")
                
                # Show equation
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
                
                # Animated visualization
                if show_animation:
                    st.markdown("#### 🎬 Animated Vector Arithmetic")
                    anim_fig = create_animated_arithmetic_plot(
                        words, vectors, coeffs, result_vector, nearest[0][0]
                    )
                    st.plotly_chart(anim_fig, use_container_width=True)
                    st.info("▶ Click 'Play' to see how vectors are added step-by-step!")
                
                # Static 3D Visualization
                st.markdown("#### 🎨 3D Visualization")
                fig = plot_vectors_3d(words, vectors, nearest[0][0], result_vector)
                st.plotly_chart(fig, use_container_width=True)
                
                # Cosine similarities
                with st.expander("📐 Detailed Similarity Scores"):
                    st.markdown("**Cosine Similarity Matrix**")
                    
                    all_words_display = words + [f"**{nearest[0][0]}** (result)"]
                    all_vectors_display = np.vstack([vectors, result_vector.reshape(1, -1)])
                    
                    n = len(all_vectors_display)
                    sim_matrix = np.zeros((n, n))
                    for i in range(n):
                        for j in range(n):
                            sim_matrix[i, j] = np.dot(all_vectors_display[i], all_vectors_display[j]) / (
                                np.linalg.norm(all_vectors_display[i]) * np.linalg.norm(all_vectors_display[j])
                            )
                    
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
    
    with tab2:
        sentence_embedding_demo()
    
    with tab3:
        st.markdown("## 🎲 Why Training Matters: Trained vs Random Embeddings")
        st.markdown("""
        This comparison shows why we train embeddings on large text corpora. 
        Random vectors have no semantic meaning, while trained embeddings capture relationships.
        """)
        
        if 'vectors' in st.session_state and 'result_vector' in st.session_state:
            compare_with_random(
                st.session_state['words'],
                st.session_state['vectors'],
                st.session_state['result_vector'],
                model,
                st.session_state['nearest']
            )
        else:
            st.info("👈 First compute some embedding arithmetic in the 'Vector Arithmetic' tab, then come back here to see the comparison!")

def render():
    embedding_arithmetic_panel()