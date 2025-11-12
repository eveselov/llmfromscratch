# 🧠 What This Does
# - Simulates how token embeddings evolve during training epochs
# - Uses a realistic simulation based on actual embedding behavior patterns
# - Shows multiple tokens and layers evolving simultaneously
# - Demonstrates convergence patterns seen in real LLM training

# 🎓 Educational Value
# - Illustrates how embeddings start random and converge to meaningful representations
# - Shows different convergence rates for different layers (early layers stabilize first)
# - Demonstrates how semantically similar tokens converge to nearby regions

# 🛠️ Simulation Approach
# - Uses the final trained GPT-2 embeddings as target
# - Generates realistic training trajectories by:
#   * Starting from random initialization
#   * Adding decreasing noise that simulates gradient descent
#   * Different convergence rates for different layers
#   * Layer-specific variance patterns

import streamlit as st
import torch
from transformers import GPT2Tokenizer, GPT2Model
import numpy as np
from core.plot_embeddings import plot_embedding_trajectories
from core.projector import reduce_dims

def simulate_training_trajectory(final_embedding, num_epochs=20, layer_depth=0, seed=None):
    """
    Simulate how an embedding evolves from random initialization to trained state.
    
    Args:
        final_embedding: The final trained embedding vector
        num_epochs: Number of training epochs to simulate
        layer_depth: Layer number (0-11 for GPT-2), affects convergence rate
        seed: Random seed for reproducibility
    
    Returns:
        Array of shape (num_epochs, embedding_dim) showing evolution
    """
    if seed is not None:
        np.random.seed(seed)
    
    dim = len(final_embedding)
    
    # Early layers converge faster, deep layers converge slower
    convergence_rate = 0.3 - (layer_depth * 0.015)
    
    # Initialize randomly (simulating random initialization)
    # Scale similar to typical Xavier/He initialization
    initial = np.random.randn(dim) * np.sqrt(2.0 / dim)
    
    trajectory = []
    current = initial.copy()
    
    for epoch in range(num_epochs):
        # Progress through training (0 to 1)
        progress = epoch / (num_epochs - 1)
        
        # Interpolate from initial to final with non-linear convergence
        # Use exponential decay to simulate gradient descent
        alpha = 1 - np.exp(-convergence_rate * epoch)
        
        # Move towards target
        target_direction = final_embedding - current
        step = target_direction * convergence_rate
        
        # Add noise that decreases over time (simulating SGD noise)
        noise_scale = (1 - progress) ** 2 * 0.1
        noise = np.random.randn(dim) * noise_scale
        
        current = current + step + noise
        trajectory.append(current.copy())
    
    return np.array(trajectory)

def render():
    st.subheader("🎯 Learning Trajectory Explorer")
    st.write("Simulate how token embeddings evolve during training epochs across different layers.")
    
    # Educational note
    with st.expander("ℹ️ About this simulation"):
        st.write("""
        This panel simulates the training process to demonstrate how embeddings evolve:
        - **Random Initialization**: Embeddings start as random vectors
        - **Convergence**: They gradually move toward meaningful representations
        - **Layer Differences**: Early layers stabilize faster than deep layers
        - **Noise**: Training noise decreases as the model converges
        
        ⚠️ Note: This is a simulation for educational purposes, not actual training.
        """)
    
    # Input text
    text = st.text_input("Enter text", "The quick brown fox jumps over the lazy dog")
    
    # Tokenizer preview
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    token_ids = tokenizer(text)["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    token_labels = [f"{i}: {tok}" for i, tok in enumerate(tokens)]
    
    # Token selection
    selected_labels = st.multiselect(
        "Select token positions", 
        options=token_labels, 
        default=[token_labels[min(3, len(token_labels)-1)]]
    )
    selected_positions = [int(label.split(":")[0]) for label in selected_labels]
    
    # Layer selection
    layer_options = [f"Layer {i}" for i in range(13)]  # GPT-2 has 13 layers (0-12)
    selected_layer_labels = st.multiselect(
        "Select layers",
        options=layer_options,
        default=["Layer 0", "Layer 6", "Layer 12"]
    )
    selected_layers = [int(label.split()[1]) for label in selected_layer_labels]
    
    # Training parameters
    col1, col2, col3 = st.columns(3)
    with col1:
        num_epochs = st.slider("Number of epochs", 10, 50, 20)
    with col2:
        method = st.selectbox("Projection method", ["pca", "tsne", "umap"])
    with col3:
        random_seed = st.number_input("Random seed", 0, 1000, 42)
    
    visualize = st.button("Simulate Training")
    
    if visualize and selected_positions and selected_layers:
        with st.spinner("Loading model and simulating training..."):
            # Load model
            model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
            model.eval()
            
            # Get final trained embeddings
            inputs = tokenizer(text, return_tensors="pt")
            with torch.no_grad():
                outputs = model(**inputs)
            hidden_states = outputs.hidden_states
            
            # Collect all trajectories for dimensionality reduction
            all_points = []
            trajectory_data = []
            
            for layer_idx in selected_layers:
                for pos in selected_positions:
                    token_label = tokens[pos]
                    final_embedding = hidden_states[layer_idx][0][pos].numpy()
                    
                    # Simulate training trajectory
                    trajectory = simulate_training_trajectory(
                        final_embedding,
                        num_epochs=num_epochs,
                        layer_depth=layer_idx,
                        seed=random_seed + layer_idx + pos  # Unique seed per trajectory
                    )
                    
                    all_points.append(trajectory)
                    trajectory_data.append({
                        "points": trajectory,
                        "layer": layer_idx,
                        "position": pos,
                        "token": token_label
                    })
            
            # Reduce dimensions on all points together
            all_points_flat = np.vstack(all_points)
            reduced_flat = reduce_dims(all_points_flat, method=method)
            
            # Split back into trajectories
            idx = 0
            trajectory_groups = {}
            
            for traj_info in trajectory_data:
                n_points = len(traj_info["points"])
                reduced_trajectory = reduced_flat[idx:idx + n_points]
                idx += n_points
                
                # Group by layer
                layer_key = f"Layer {traj_info['layer']}"
                if layer_key not in trajectory_groups:
                    trajectory_groups[layer_key] = []
                
                trajectory_groups[layer_key].append({
                    "points": reduced_trajectory,
                    "label": f"{traj_info['token']} @ pos {traj_info['position']}"
                })
            
            # Format for plotting
            plot_groups = [
                {"label": layer_name, "trajectories": trajs}
                for layer_name, trajs in trajectory_groups.items()
            ]
            
            # Plot
            fig = plot_embedding_trajectories(
                trajectory_groups=plot_groups,
                title=f"Training Evolution: {num_epochs} Epochs ({method.upper()})"
            )
            st.pyplot(fig)
            
            # Add insights
            st.success("✅ Simulation complete!")
            st.write("""
            **What you're seeing:**
            - Each line shows how a token's embedding evolves from epoch 0 (start) to final epoch
            - Different colors represent different layers
            - Notice how trajectories start scattered and converge toward final representations
            - Early layers (Layer 0) typically show faster convergence than deep layers (Layer 12)
            """)