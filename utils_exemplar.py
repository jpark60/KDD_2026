import torch
import numpy as np
from sklearn.cluster import MiniBatchKMeans
import gc

import config


def kmeans_exemplar_selection(nb_cluster, D, files_iter, nb_protos_cl):
    n_samples = len(files_iter)
    
    if n_samples <= nb_protos_cl:
        return files_iter.tolist()
    
    n_clusters = min(nb_cluster, n_samples)
    
    if n_clusters <= 1:
        selected_indices = np.random.choice(n_samples, nb_protos_cl, replace=False)
        return [files_iter[i] for i in selected_indices]
    
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, batch_size=256, max_iter=100, random_state=config.SEED, n_init=10)
    kmeans.fit(D.T)
    
    cluster_sizes = np.bincount(kmeans.labels_, minlength=n_clusters)
    total_samples = sum(cluster_sizes)
    
    samples_per_cluster = {}
    total_allocated = 0
    
    for cluster_id in range(n_clusters):
        proportion = cluster_sizes[cluster_id] / total_samples
        n_samples_cluster = int(proportion * nb_protos_cl) 
        samples_per_cluster[cluster_id] = n_samples_cluster
        total_allocated += n_samples_cluster
    
    # Distribute remaining samples
    remaining = nb_protos_cl - total_allocated
    if remaining > 0:
        sorted_clusters = np.argsort(cluster_sizes)[::-1]
        for i in range(remaining):
            cluster_id = sorted_clusters[i % n_clusters]
            samples_per_cluster[cluster_id] += 1
    
    # Select exemplars
    selected_exemplars = []
    for cluster_idx, n_samples in samples_per_cluster.items():
        if n_samples == 0:
            continue
            
        # Cluster member indices
        cluster_samples_idx = np.where(kmeans.labels_ == cluster_idx)[0]
        
        if len(cluster_samples_idx) == 0:
            continue
        
        # Compute distances to cluster center
        cluster_samples = D.T[cluster_samples_idx]
        distances = np.linalg.norm(cluster_samples - kmeans.cluster_centers_[cluster_idx], axis=1)
        
        # Select closest samples
        sorted_idx = cluster_samples_idx[np.argsort(distances)]
        n_select = min(n_samples, len(cluster_samples_idx))
        selected_exemplars.extend(sorted_idx[:n_select])
    
    # Return file indices
    selected_files = [files_iter[idx] for idx in selected_exemplars]
    
    # Clean up memory
    del kmeans
    gc.collect()
    
    return selected_files


def create_train_step(model, criterion, optimizer):
    """Create train step function for exemplar refinement"""
    def train_step(x, y):
        model.train()
        optimizer.zero_grad()
        
        logits, _ = model(x)
        loss = criterion(logits, y)
        
        loss.backward()
        optimizer.step()
        
        return loss
    
    return train_step


def run_exemplar_refinement(model_train, ex_loader, exemplar_epochs, loss_fn, optimizer, device, fixed_loader=None, early_stop_config=None):
    """Run exemplar refinement"""
    print(f'\n[REFINEMENT] Starting for {exemplar_epochs} epochs...')
    model_train.train()

    train_step_fn = create_train_step(model_train, loss_fn, optimizer)
    
    # Early stopping setup
    stopper = None
    if early_stop_config and early_stop_config.get('enable', False) and fixed_loader is not None:
        from utils_early_stopping import PrototypeMarginStopper
        
        eps_improve = early_stop_config.get('eps_improve', 1e-4)
        k_patience = early_stop_config.get('k_patience', 3)
        max_samples = early_stop_config.get('max_samples', 512)
        min_epochs = early_stop_config.get('min_epochs', 0)
        
        stopper = PrototypeMarginStopper(
            model=model_train,
            ex_loader=ex_loader,
            fixed_loader=fixed_loader,
            device=device,
            eps_improve=eps_improve,
            k_patience=k_patience,
            max_samples=max_samples,
            min_epochs=min_epochs
        )
        stopper.start()
    
    actual_epochs = 0
    for epoch in range(exemplar_epochs):
        epoch_loss = 0.0
        num_batches = 0
        for inputs, labels in ex_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            loss = train_step_fn(inputs, labels)
            epoch_loss += loss.item() if hasattr(loss, 'item') else float(loss)
            num_batches += 1
        avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
        actual_epochs = epoch + 1
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f'[REFINEMENT] Epoch {epoch+1}/{exemplar_epochs}, Loss: {avg_loss:.6f}')
        
        # Early stopping check
        if stopper is not None:
            result = stopper.step(tag=f'epoch_{epoch+1}')
            if result['stop']:
                print(f'[REFINEMENT] Early stopping at epoch {epoch+1}/{exemplar_epochs}')
                break
    
    # print(f'[REFINEMENT] Completed {actual_epochs} epochs') 

def mean_exemplar_selection(D, files_iter, nb_protos_cl, method='mean'):
    n_samples = D.shape[1]
    selected_exemplars = []
    
    if method == 'random':
        all_indices = np.arange(n_samples)
        np.random.shuffle(all_indices)
        selected_exemplars = all_indices[:min(nb_protos_cl, n_samples)].tolist()
        
    elif method == 'mean':
        mu = np.mean(D, axis=1)
        w_t = mu.copy()
        step_t = 0
        
        while len(selected_exemplars) < nb_protos_cl and step_t < n_samples * 2:
            tmp_t = np.dot(w_t, D)
            ind_max = np.argmax(tmp_t)
            w_t = w_t + mu - D[:, ind_max]
            step_t += 1
            
            # Add if not duplicate
            if ind_max not in selected_exemplars:
                selected_exemplars.append(ind_max)
        
        # Fill remaining with random selection
        if len(selected_exemplars) < nb_protos_cl:
            remaining_indices = [i for i in range(n_samples) if i not in selected_exemplars]
            needed = nb_protos_cl - len(selected_exemplars)
            if len(remaining_indices) > 0:
                additional = np.random.choice(remaining_indices, min(needed, len(remaining_indices)), replace=False)
                selected_exemplars.extend(additional.tolist())
    
    else:
        all_indices = np.arange(n_samples)
        np.random.shuffle(all_indices)
        selected_exemplars = all_indices[:min(nb_protos_cl, n_samples)].tolist()
    
    # Return file indices
    selected_files = [files_iter[idx] for idx in selected_exemplars]
    return selected_files