import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gensim.downloader as api
from sentence_transformers import SentenceTransformer
from typing import List, Tuple, Dict
import pandas as pd

@st.cache_resource
def load_models():
    """Load both word and sentence embedding models"""
    with st.spinner("Loading embedding models... (first run may take a minute)"):
        word_model = api.load('glove-wiki-gigaword-100')
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
    return word_model, sentence_model

def get_word_embedding(word: str, word_model) -> np.ndarray:
    """Get embedding for a single word"""
    try:
        return word_model[word.lower()]
    except KeyError:
        return None

def get_phrase_embedding_mean(phrase: str, word_model) -> Tuple[np.ndarray, List[str]]:
    """Get phrase embedding by averaging word embeddings"""
    words = phrase.lower().split()
    valid_words = []
    vectors = []
    
    for word in words:
        vec = get_word_embedding(word, word_model)
        if vec is not None:
            vectors.append(vec)
            valid_words.append(word)
    
    if vectors:
        return np.mean(vectors, axis=0), valid_words
    return None, []

def get_phrase_embedding_weighted(phrase: str, word_model) -> Tuple[np.ndarray, List[str], List[float]]:
    """Get phrase embedding with TF-IDF-like weighting (simple version)"""
    words = phrase.lower().split()
    valid_words = []
    vectors = []
    weights = []
    
    for word in words:
        vec = get_word_embedding(word, word_model)
        if vec is not None:
            vectors.append(vec)
            valid_words.append(word)
            weight = min(len(word) / 10.0, 1.0)
            weights.append(weight)
    
    if vectors:
        weights = np.array(weights) / sum(weights)
        weighted_vec = sum(w * v for w, v in zip(weights, vectors))
        return weighted_vec, valid_words, weights.tolist()
    return None, [], []

def get_sentence_embedding(sentence: str, sentence_model) -> np.ndarray:
    """Get contextual sentence embedding"""
    return sentence_model.encode(sentence)

def get_word_as_sentence_embedding(word: str, sentence_model) -> np.ndarray:
    """Get embedding for a single word using the sentence model"""
    return sentence_model.encode(word)

def compute_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Compute cosine similarity between two vectors"""
    if len(vec1) != len(vec2):
        raise ValueError(f"Vector dimension mismatch: {len(vec1)} vs {len(vec2)}")
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def visualize_embedding_comparison(examples: List[Dict], word_model, sentence_model, comparison_type: str = "word_space"):
    """Create comprehensive visualization comparing different embedding methods
    
    Args:
        comparison_type: 'word_space' (100D GloVe only) or 'sentence_space' (384D transformer)
    """
    from sklearn.decomposition import PCA
    
    all_embeddings = []
    labels = []
    colors = []
    symbols = []
    sizes = []
    
    color_map = {
        'word': 'lightblue',
        'phrase_mean': 'lightgreen',
        'phrase_weighted': 'yellow',
        'sentence': 'red',
        'word_contextual': 'orange'
    }
    
    symbol_map = {
        'word': 'circle',
        'phrase_mean': 'square',
        'phrase_weighted': 'diamond',
        'sentence': 'star',
        'word_contextual': 'circle-open'
    }
    
    size_map = {
        'word': 10,
        'phrase_mean': 12,
        'phrase_weighted': 12,
        'sentence': 15,
        'word_contextual': 10
    }
    
    # Collect embeddings based on comparison type
    for example in examples:
        text = example['text']
        emb_type = example['type']
        
        if comparison_type == "word_space":
            # Use only word-based embeddings (100D)
            if emb_type == 'word':
                emb = get_word_embedding(text, word_model)
            elif emb_type == 'phrase_mean':
                emb, _ = get_phrase_embedding_mean(text, word_model)
            elif emb_type == 'phrase_weighted':
                emb, _, _ = get_phrase_embedding_weighted(text, word_model)
            else:  # sentence - skip for word space
                continue
        else:  # sentence_space
            # Use sentence model for everything (384D)
            emb = get_sentence_embedding(text, sentence_model)
            # For visualization, mark if it's originally a word
            if emb_type == 'word':
                emb_type = 'word_contextual'
        
        if emb is not None:
            all_embeddings.append(emb)
            labels.append(text)
            colors.append(color_map[emb_type])
            symbols.append(symbol_map[emb_type])
            sizes.append(size_map[emb_type])
    
    if len(all_embeddings) < 2:
        st.error("Not enough valid embeddings to visualize")
        return None
    
    # Apply PCA to reduce to 3D
    embeddings_array = np.array(all_embeddings)
    pca = PCA(n_components=min(3, len(all_embeddings)))
    embeddings_3d = pca.fit_transform(embeddings_array)
    
    # Create 3D scatter plot
    fig = go.Figure()
    
    # Group by type for legend
    emb_types_present = list(set([ex['type'] for ex in examples]))
    
    for emb_type in emb_types_present:
        if comparison_type == "sentence_space" and emb_type == "word":
            emb_type_check = "word_contextual"
        else:
            emb_type_check = emb_type
            
        indices = []
        for i, ex in enumerate(examples):
            check_type = ex['type']
            if comparison_type == "sentence_space" and check_type == "word":
                check_type = "word_contextual"
            if check_type == emb_type and i < len(embeddings_3d):
                indices.append(i)
        
        if indices:
            display_name = emb_type_check.replace('_', ' ').title()
            if emb_type_check == 'word_contextual':
                display_name = "Word (Contextual)"
                
            fig.add_trace(go.Scatter3d(
                x=embeddings_3d[indices, 0],
                y=embeddings_3d[indices, 1] if embeddings_3d.shape[1] > 1 else np.zeros(len(indices)),
                z=embeddings_3d[indices, 2] if embeddings_3d.shape[1] > 2 else np.zeros(len(indices)),
                mode='markers+text',
                marker=dict(
                    size=size_map.get(emb_type_check, 10),
                    color=color_map.get(emb_type_check, 'gray'),
                    symbol='circle', # ??? symbol_map.get(emb_type_check, 'circle'),
                    line=dict(width=1, color='black')
                ),
                text=[labels[i] for i in indices],
                textposition='top center',
                textfont=dict(size=9),
                name=display_name,
                hovertext=[f"{labels[i]}<br>Type: {emb_type_check}" for i in indices],
                hoverinfo='text'
            ))
    
    space_name = "Word Embedding Space (100D)" if comparison_type == "word_space" else "Sentence Embedding Space (384D)"
    
    fig.update_layout(
        title=f"{space_name} - PCA from {len(all_embeddings)} embeddings",
        scene=dict(
            xaxis_title="PC1",
            yaxis_title="PC2",
            zaxis_title="PC3",
        ),
        height=600,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    return fig

def create_similarity_heatmap(texts: List[str], embeddings: List[np.ndarray], labels: List[str]):
    """Create similarity heatmap for a set of embeddings"""
    n = len(embeddings)
    sim_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            sim_matrix[i, j] = compute_similarity(embeddings[i], embeddings[j])
    
    fig = go.Figure(data=go.Heatmap(
        z=sim_matrix,
        x=labels,
        y=labels,
        colorscale='RdBu',
        zmid=0,
        text=np.round(sim_matrix, 3),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Similarity")
    ))
    
    fig.update_layout(
        title="Cosine Similarity Matrix",
        height=500,
        xaxis={'side': 'bottom'},
    )
    
    return fig

def hierarchical_composition_demo(word_model, sentence_model):
    """Demonstrate how embeddings compose hierarchically"""
    st.subheader("🏗️ Hierarchical Composition: Building Up from Words")
    
    st.markdown("""
    See how meaning builds up from individual words to complete sentences.
    Try examples with ambiguous words to see how context changes embeddings.
    
    **Note**: We compare embeddings **within** the same embedding space (either word-based or sentence-based).
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        example_set = st.selectbox(
            "Choose an example:",
            ["Custom", "Bank (River vs Money)", "Light (Weight vs Illumination)", "Python (Snake vs Programming)"]
        )
    
    if example_set == "Custom":
        word = st.text_input("Single word:", "bank")
        phrase = st.text_input("Short phrase:", "river bank")
        sentence = st.text_input("Full sentence:", "We sat by the river bank")
    elif example_set == "Bank (River vs Money)":
        word = "bank"
        phrase = "river bank"
        sentence = "We sat by the river bank and watched the water flow"
    elif example_set == "Light (Weight vs Illumination)":
        word = "light"
        phrase = "light object"
        sentence = "The feather is a very light object"
    else:  # Python
        word = "python"
        phrase = "python programming"
        sentence = "I learned python programming last year"
    
    with col2:
        embedding_space = st.radio(
            "Embedding space to use:",
            ["Sentence Space (Contextual)", "Word Space (Static)"],
            help="Choose which embedding model to use for comparison"
        )
    
    if st.button("🔍 Analyze Hierarchical Embeddings", type="primary"):
        with st.spinner("Computing embeddings..."):
            
            if embedding_space == "Sentence Space (Contextual)":
                # Use sentence model for everything - all 384D
                word_emb = get_sentence_embedding(word, sentence_model)
                phrase_emb = get_sentence_embedding(phrase, sentence_model)
                sent_emb = get_sentence_embedding(sentence, sentence_model)
                space_name = "Sentence Transformer (384D)"
            else:
                # Use word model for word and phrase - all 100D
                word_emb = get_word_embedding(word, word_model)
                phrase_emb, phrase_words = get_phrase_embedding_mean(phrase, word_model)
                # For sentence, average all words
                sent_emb, sent_words = get_phrase_embedding_mean(sentence, word_model)
                space_name = "GloVe Word Embeddings (100D)"
            
            if word_emb is None:
                st.error(f"Word '{word}' not found in vocabulary")
                return
            
            if phrase_emb is None or sent_emb is None:
                st.error("Could not compute all embeddings")
                return
            
            # Compare embeddings
            st.success(f"✅ Analysis complete using {space_name}!")
            
            # Show composition
            st.markdown("### 📊 Embedding Progression")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("#### 🔤 Single Word")
                st.code(word)
                st.metric("Dimension", len(word_emb))
                st.metric("Norm", f"{np.linalg.norm(word_emb):.4f}")
            
            with col2:
                st.markdown("#### 📝 Phrase")
                st.code(phrase)
                st.metric("Dimension", len(phrase_emb))
                st.metric("Norm", f"{np.linalg.norm(phrase_emb):.4f}")
                if embedding_space == "Word Space (Static)":
                    st.caption(f"Averaged: {', '.join(phrase_words)}")
            
            with col3:
                st.markdown("#### 📖 Sentence")
                st.code(sentence[:50] + "..." if len(sentence) > 50 else sentence)
                st.metric("Dimension", len(sent_emb))
                st.metric("Norm", f"{np.linalg.norm(sent_emb):.4f}")
                if embedding_space == "Word Space (Static)":
                    st.caption("Word averaging")
                else:
                    st.caption("Context-aware")
            
            # Similarity comparisons
            st.markdown("### 🎯 Similarity Analysis")
            
            sim_word_phrase = compute_similarity(word_emb, phrase_emb)
            sim_word_sent = compute_similarity(word_emb, sent_emb)
            sim_phrase_sent = compute_similarity(phrase_emb, sent_emb)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Word ↔ Phrase",
                    f"{sim_word_phrase:.4f}",
                    help="How much does adding words change meaning?"
                )
            
            with col2:
                st.metric(
                    "Word ↔ Sentence",
                    f"{sim_word_sent:.4f}",
                    help="Does the word retain its meaning in context?"
                )
            
            with col3:
                st.metric(
                    "Phrase ↔ Sentence",
                    f"{sim_phrase_sent:.4f}",
                    help="How similar are phrase and full sentence?"
                )
            
            # Visualization
            st.markdown("### 🎨 Visual Comparison")
            
            if embedding_space == "Sentence Space (Contextual)":
                examples = [
                    {'text': word, 'type': 'word'},
                    {'text': phrase, 'type': 'sentence'},
                    {'text': sentence, 'type': 'sentence'}
                ]
                comp_type = "sentence_space"
            else:
                examples = [
                    {'text': word, 'type': 'word'},
                    {'text': phrase, 'type': 'phrase_mean'},
                    {'text': sentence, 'type': 'phrase_mean'}
                ]
                comp_type = "word_space"
            
            fig = visualize_embedding_comparison(examples, word_model, sentence_model, comp_type)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            
            # Heatmap
            embeddings = [word_emb, phrase_emb, sent_emb]
            labels = [f"Word: {word}", f"Phrase: {phrase[:20]}...", f"Sent: {sentence[:20]}..."]
            
            fig_heat = create_similarity_heatmap([word, phrase, sentence], embeddings, labels)
            st.plotly_chart(fig_heat, use_container_width=True)
            
            # Key insights
            with st.expander("💡 Key Insights"):
                if embedding_space == "Sentence Space (Contextual)":
                    st.markdown(f"""
                    **Using Sentence Transformer (Contextual Embeddings - 384D)**
                    
                    1. **Single Word**: '{word}' encoded with minimal context
                       - The model still produces 384D vector even for single word
                    
                    2. **Phrase**: '{phrase}' - context begins to emerge
                       - Similarity to word: {sim_word_phrase:.3f}
                       - The model understands word relationships
                    
                    3. **Full Sentence**: '{sentence}'
                       - Similarity to word: {sim_word_sent:.3f}
                       - Full context allows disambiguation
                       - This is what modern LLMs use!
                    
                    **Why contextual?** Each word's representation depends on surrounding words through attention mechanisms.
                    """)
                else:
                    st.markdown(f"""
                    **Using GloVe Word Embeddings (Static - 100D)**
                    
                    1. **Single Word**: '{word}' has one fixed representation
                       - Same vector regardless of context
                    
                    2. **Phrase (Mean)**: Simple average of word vectors
                       - Similarity to word: {sim_word_phrase:.3f}
                       - No understanding of word order or grammar
                    
                    3. **Sentence (Mean)**: Average of all word vectors
                       - Similarity to word: {sim_word_sent:.3f}
                       - Cannot disambiguate word meanings
                    
                    **Limitation**: Static embeddings don't capture context! This is why we moved to transformers.
                    """)

def pooling_strategies_demo(word_model, sentence_model):
    """Demonstrate different pooling strategies for phrase embeddings"""
    st.subheader("🎲 Pooling Strategies: How to Combine Word Embeddings")
    
    st.markdown("""
    When creating phrase embeddings from word embeddings, we need to **pool** (combine) individual word vectors.
    Different strategies produce different results!
    
    **Note**: This demonstrates pooling in the **static word embedding space** (100D GloVe).
    """)
    
    phrase = st.text_input("Enter a phrase:", "the quick brown fox")
    
    if st.button("📊 Compare Pooling Strategies", type="primary"):
        words = phrase.lower().split()
        vectors = []
        valid_words = []
        
        for word in words:
            vec = get_word_embedding(word, word_model)
            if vec is not None:
                vectors.append(vec)
                valid_words.append(word)
        
        if len(vectors) < 2:
            st.error("Need at least 2 valid words")
            return
        
        vectors_array = np.array(vectors)
        
        # Different pooling strategies
        mean_pool = np.mean(vectors_array, axis=0)
        max_pool = np.max(vectors_array, axis=0)
        min_pool = np.min(vectors_array, axis=0)
        sum_pool = np.sum(vectors_array, axis=0)
        sum_norm = sum_pool / np.linalg.norm(sum_pool)
        
        # Weighted pooling (by word length)
        weights = np.array([len(w) for w in valid_words])
        weights = weights / weights.sum()
        weighted_pool = np.average(vectors_array, axis=0, weights=weights)
        
        st.success(f"✅ Analyzed {len(valid_words)} words: {', '.join(valid_words)}")
        
        # Display pooling results
        st.markdown("### 📊 Pooling Strategy Results")
        
        pooling_results = {
            "Mean Pooling": mean_pool,
            "Max Pooling": max_pool,
            "Min Pooling": min_pool,
            "Sum (Normalized)": sum_norm,
            "Weighted (by length)": weighted_pool,
        }
        
        # Statistics table
        stats_data = []
        for name, vec in pooling_results.items():
            stats_data.append({
                "Strategy": name,
                "Dimension": len(vec),
                "L2 Norm": f"{np.linalg.norm(vec):.4f}",
                "Mean Value": f"{np.mean(vec):.4f}",
                "Std Dev": f"{np.std(vec):.4f}",
                "Min": f"{np.min(vec):.4f}",
                "Max": f"{np.max(vec):.4f}"
            })
        
        df_stats = pd.DataFrame(stats_data)
        st.dataframe(df_stats, use_container_width=True)
        
        # Compare similarities between strategies
        st.markdown("### 🎯 Inter-Strategy Similarity")
        st.markdown("How similar are the different pooling strategies to each other?")
        
        strategy_names = list(pooling_results.keys())
        strategy_vecs = list(pooling_results.values())
        
        n = len(strategy_vecs)
        sim_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                sim_matrix[i, j] = compute_similarity(strategy_vecs[i], strategy_vecs[j])
        
        fig_heat = go.Figure(data=go.Heatmap(
            z=sim_matrix,
            x=strategy_names,
            y=strategy_names,
            colorscale='RdBu',
            zmid=0.8,
            text=np.round(sim_matrix, 3),
            texttemplate='%{text}',
            textfont={"size": 10},
            colorbar=dict(title="Similarity")
        ))
        
        fig_heat.update_layout(
            title="Similarity Between Pooling Strategies",
            height=500
        )
        
        st.plotly_chart(fig_heat, use_container_width=True)
        
        # Visual distribution comparison
        st.markdown("### 📈 Embedding Value Distributions")
        
        fig_dist = go.Figure()
        
        for name, vec in pooling_results.items():
            fig_dist.add_trace(go.Box(
                y=vec[:50],  # Show first 50 dimensions
                name=name,
                boxmean='sd'
            ))
        
        fig_dist.update_layout(
            title="Distribution of Embedding Values (First 50 Dimensions)",
            yaxis_title="Value",
            height=400
        )
        
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Comparison with sentence transformer
        st.markdown("### 🆚 Comparison with Sentence Transformer")
        sent_emb = get_sentence_embedding(phrase, sentence_model)
        
        st.info(f"""
        **Sentence Transformer** produces a {len(sent_emb)}-dimensional embedding using attention mechanisms.
        
        **Static pooling strategies** produce {len(mean_pool)}-dimensional embeddings from word vectors.
        
        ⚠️ **Different dimensionalities** ({len(sent_emb)}D vs {len(mean_pool)}D) mean we cannot directly compare them with cosine similarity.
        However, sentence transformers learn optimal "pooling" through attention - much more sophisticated than simple averaging!
        """)
        
        with st.expander("💡 Understanding Pooling Strategies"):
            st.markdown("""
            **Mean Pooling** (Most Common):
            - Averages all word vectors
            - Treats all words equally
            - Good general-purpose baseline
            
            **Max Pooling**:
            - Takes maximum value for each dimension
            - Captures strongest features
            - Can be dominated by outliers
            
            **Min Pooling**:
            - Takes minimum value for each dimension
            - Rarely used alone
            - Sensitive to negative outliers
            
            **Sum Pooling (Normalized)**:
            - Adds all vectors, then normalizes
            - Similar to mean but preserves total magnitude
            
            **Weighted Pooling**:
            - Gives more weight to "important" words
            - Can use TF-IDF, attention, or simple heuristics
            - More flexible but needs weighting scheme
            
            **Sentence Transformer** (Best):
            - Uses attention mechanism to learn optimal weighting
            - Context-aware: words attend to each other
            - This is what modern LLMs use!
            - But produces different dimensionality (384D vs 100D)
            """)

def contextual_disambiguation_demo(sentence_model):
    """Show how sentence embeddings disambiguate word meanings"""
    st.subheader("🎭 Context Matters: Word Disambiguation")
    
    st.markdown("""
    The same word can have completely different meanings in different contexts.
    Sentence embeddings capture this through contextual understanding.
    
    **Using**: Sentence Transformer (384D contextual embeddings)
    """)
    
    # Predefined examples
    examples = {
        "Bank": [
            "I deposited money at the bank",
            "We sat on the river bank",
            "The plane had to bank sharply"
        ],
        "Light": [
            "Turn on the light please",
            "This box is very light",
            "I'll have a light lunch"
        ],
        "Spring": [
            "Flowers bloom in spring",
            "The spring in the mattress broke",
            "Water will spring from the well"
        ],
        "Custom": []
    }
    
    selected = st.selectbox("Choose ambiguous word:", list(examples.keys()))
    
    if selected == "Custom":
        num_sentences = st.number_input("Number of sentences:", min_value=2, max_value=5, value=3)
        sentences = []
        for i in range(num_sentences):
            sent = st.text_input(f"Sentence {i+1}:", key=f"sent_{i}")
            if sent:
                sentences.append(sent)
    else:
        sentences = examples[selected]
        st.markdown("**Example sentences:**")
        for i, sent in enumerate(sentences, 1):
            st.markdown(f"{i}. *{sent}*")
    
    if st.button("🔍 Analyze Contextual Differences", type="primary") and len(sentences) >= 2:
        # Get embeddings
        embeddings = [get_sentence_embedding(sent, sentence_model) for sent in sentences]
        
        # Compute pairwise similarities
        st.markdown("### 📊 Contextual Similarity Matrix")
        
        n = len(sentences)
        sim_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                sim_matrix[i, j] = compute_similarity(embeddings[i], embeddings[j])
        
        # Create heatmap
        labels = [f"S{i+1}" for i in range(n)]
        
        fig = go.Figure(data=go.Heatmap(
            z=sim_matrix,
            x=labels,
            y=labels,
            colorscale='RdYlGn',
            zmid=0.5,
            text=np.round(sim_matrix, 3),
            texttemplate='%{text}',
            textfont={"size": 12},
            colorbar=dict(title="Similarity")
        ))
        
        fig.update_layout(
            title="How Similar Are These Sentences?",
            height=400,
            annotations=[
                dict(
                    x=i,
                    y=n,
                    text=f"S{i+1}: {sentences[i][:40]}...",
                    showarrow=False,
                    xref="x",
                    yref="paper",
                    yanchor="bottom",
                    font=dict(size=9)
                )
                for i in range(n)
            ]
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Find most different pair
        min_sim = 1.0
        min_pair = (0, 1)
        for i in range(n):
            for j in range(i+1, n):
                if sim_matrix[i, j] < min_sim:
                    min_sim = sim_matrix[i, j]
                    min_pair = (i, j)
        
        st.markdown(f"""
        ### 🎯 Key Finding
        
        **Most Different Meanings:**
        - Sentence {min_pair[0]+1}: *"{sentences[min_pair[0]]}"*
        - Sentence {min_pair[1]+1}: *"{sentences[min_pair[1]]}"*
        - Similarity: **{min_sim:.4f}** (lower = more different meanings)
        
        💡 **This shows that sentence embeddings successfully distinguish different meanings of the same word based on context!**
        """)
        
        # 3D visualization
        if n >= 3:
            from sklearn.decomposition import PCA
            
            pca = PCA(n_components=min(3, n))
            embeddings_3d = pca.fit_transform(np.array(embeddings))
            
            fig_3d = go.Figure(data=[go.Scatter3d(
                x=embeddings_3d[:, 0],
                y=embeddings_3d[:, 1] if embeddings_3d.shape[1] > 1 else np.zeros(n),
                z=embeddings_3d[:, 2] if embeddings_3d.shape[1] > 2 else np.zeros(n),
                mode='markers+text',
                marker=dict(size=12, color=list(range(n)), colorscale='Viridis'),
                text=[f"S{i+1}" for i in range(n)],
                textposition='top center',
                hovertext=[sent[:50] + "..." for sent in sentences],
                hoverinfo='text'
            )])
            
            fig_3d.update_layout(
                title="Sentences in Embedding Space (384D Sentence Transformer)",
                scene=dict(
                    xaxis_title="PC1",
                    yaxis_title="PC2",
                    zaxis_title="PC3"
                ),
                height=500
            )
            
            st.plotly_chart(fig_3d, use_container_width=True)

def word_phrase_sentence_panel():
    """Main panel for word vs phrase vs sentence embeddings"""
    
    st.header("📊 Word vs Phrase vs Sentence Embeddings")
    st.markdown("""
    Understand how embeddings work at different levels of granularity, from individual words
    to complete sentences, and how context changes meaning.
    
    ⚠️ **Important**: Word embeddings (100D) and sentence embeddings (384D) live in different spaces.
    We compare them separately within their own spaces.
    """)
    
    # Load models
    word_model, sentence_model = load_models()
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🏗️ Hierarchical Composition",
        "🎲 Pooling Strategies", 
        "🎭 Contextual Disambiguation",
        "📚 Batch Comparison"
    ])
    
    with tab1:
        hierarchical_composition_demo(word_model, sentence_model)
    
    with tab2:
        pooling_strategies_demo(word_model, sentence_model)
    
    with tab3:
        contextual_disambiguation_demo(sentence_model)
    
    with tab4:
        st.subheader("📚 Batch Comparison Tool")
        st.markdown("""
        Compare multiple texts at once to see patterns in embeddings.
        
        **Choose your embedding space** - all comparisons will be done within that space.
        """)
        
        embedding_space = st.radio(
            "Embedding space:",
            ["Sentence Space (384D Contextual)", "Word Space (100D Static)"],
            horizontal=True
        )
        
        num_texts = st.number_input("Number of texts to compare:", min_value=2, max_value=10, value=4)
        
        texts = []
        types = []
        
        st.markdown("**Enter texts to compare:**")
        for i in range(num_texts):
            col1, col2 = st.columns([3, 1])
            with col1:
                text = st.text_input(f"Text {i+1}:", key=f"batch_text_{i}", 
                                    placeholder="e.g., 'bank', 'river bank', or full sentence")
                texts.append(text)
            with col2:
                if embedding_space == "Word Space (100D Static)":
                    text_type = st.selectbox(
                        "Type:",
                        ["Auto", "Word", "Phrase (Mean)"],
                        key=f"batch_type_{i}"
                    )
                else:
                    text_type = st.selectbox(
                        "Type:",
                        ["Sentence"],
                        key=f"batch_type_{i}",
                        disabled=True
                    )
                types.append(text_type)
        
        if st.button("🔍 Compare All", type="primary"):
            examples = []
            valid_texts = []
            
            for text, text_type in zip(texts, types):
                if not text:
                    continue
                
                valid_texts.append(text)
                
                if embedding_space == "Word Space (100D Static)":
                    if text_type == "Auto":
                        # Auto-detect based on length
                        word_count = len(text.split())
                        if word_count == 1:
                            emb_type = 'word'
                        else:
                            emb_type = 'phrase_mean'
                    else:
                        type_map = {
                            "Word": "word",
                            "Phrase (Mean)": "phrase_mean",
                        }
                        emb_type = type_map[text_type]
                    
                    examples.append({'text': text, 'type': emb_type})
                else:  # Sentence space
                    examples.append({'text': text, 'type': 'sentence'})
            
            if len(examples) >= 2:
                comp_type = "word_space" if embedding_space == "Word Space (100D Static)" else "sentence_space"
                
                fig = visualize_embedding_comparison(examples, word_model, sentence_model, comp_type)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                    
                # Compute all similarities and create heatmap
                all_embeddings = []
                all_labels = []
                
                for ex in examples:
                    text = ex['text']
                    emb_type = ex['type']
                    
                    if comp_type == "word_space":
                        if emb_type == 'word':
                            emb = get_word_embedding(text, word_model)
                        else:  # phrase_mean
                            emb, _ = get_phrase_embedding_mean(text, word_model)
                    else:  # sentence_space
                        emb = get_sentence_embedding(text, sentence_model)
                    
                    if emb is not None:
                        all_embeddings.append(emb)
                        all_labels.append(f"{text[:30]}...")
                
                if len(all_embeddings) >= 2:
                    fig_heat = create_similarity_heatmap(valid_texts, all_embeddings, all_labels)
                    st.plotly_chart(fig_heat, use_container_width=True)
                    
                    # Show statistics
                    with st.expander("📊 Embedding Statistics"):
                        stats_data = []
                        for i, (text, emb) in enumerate(zip(valid_texts, all_embeddings)):
                            stats_data.append({
                                "Text": text[:40] + "..." if len(text) > 40 else text,
                                "Dimension": len(emb),
                                "L2 Norm": f"{np.linalg.norm(emb):.4f}",
                                "Mean": f"{np.mean(emb):.4f}",
                                "Std": f"{np.std(emb):.4f}",
                                "Min": f"{np.min(emb):.4f}",
                                "Max": f"{np.max(emb):.4f}"
                            })
                        
                        df_stats = pd.DataFrame(stats_data)
                        st.dataframe(df_stats, use_container_width=True)
            else:
                st.error("Need at least 2 valid texts to compare")
        
        # Help section
        with st.expander("ℹ️ Understanding Embedding Spaces"):
            st.markdown("""
            ### Why Two Different Spaces?
            
            **Word Space (100D Static - GloVe)**:
            - Each word has ONE fixed vector
            - "bank" always has the same representation
            - Phrases created by averaging word vectors
            - Fast and simple, but context-blind
            - All embeddings are 100-dimensional
            
            **Sentence Space (384D Contextual - Transformer)**:
            - Words get different vectors based on context
            - "bank" in "river bank" ≠ "bank" in "money bank"
            - Uses attention mechanisms
            - Understands relationships and context
            - All embeddings are 384-dimensional
            
            ### Why Can't We Mix Them?
            
            You cannot compute cosine similarity between vectors of different dimensions!
            - 100D vector vs 384D vector = ❌ incompatible
            - Think of it like comparing coordinates from different map projections
            
            ### Which Should You Use?
            
            - **Research/Teaching**: Use both to show evolution from static → contextual
            - **Modern Applications**: Always use contextual (sentence transformers)
            - **Comparison**: Keep embeddings in same space for fair comparison
            """)

# Run the panel
def render():
    word_phrase_sentence_panel()
