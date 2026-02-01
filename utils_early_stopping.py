"""Prototype Margin-based Early Stopping for Exemplar Refinement

Stops when margin = d2 - d1 no longer improves
"""

import torch
import numpy as np
from collections import defaultdict


class PrototypeMarginStopper:
    """
    Prototype margin-based early stopping for exemplar refinement
    
    Args:
        model: PyTorch model with forward() or feature_extract() method
        ex_loader: DataLoader for exemplar samples (to compute prototypes)
        fixed_loader: DataLoader for fixed evaluation samples (to compute margins)
        device: torch device
        eps_improve: minimum improvement threshold for margin (default: 1e-4)
        k_patience: patience for early stopping (default: 3)
        max_samples: maximum number of samples to cache from fixed_loader (default: 512)
    """
    
    def __init__(self, model, ex_loader, fixed_loader, device, 
                 eps_improve=1e-4, k_patience=3, max_samples=512, min_epochs=0):
        self.model = model
        self.ex_loader = ex_loader
        self.fixed_loader = fixed_loader
        self.device = device
        self.eps_improve = eps_improve
        self.k_patience = k_patience
        self.max_samples = max_samples
        self.min_epochs = min_epochs
        
        # State
        self.best_margin = -float('inf')
        self.no_improve = 0
        self.history = []  # [(epoch, mean_margin), ...]
        self.current_epoch = 0
        
        # Cached fixed samples (feature 추출용)
        self.fixed_features = None
        self.fixed_labels = None
        
    def start(self):
        """Initialize: cache fixed samples from fixed_loader"""
        # print(f'[EarlyStopping] Caching {self.max_samples} samples from fixed_loader...')
        
        self.model.eval()
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in self.fixed_loader:
                inputs = inputs.to(self.device)
                
                # Feature extraction
                if hasattr(self.model, 'feature_extract'):
                    features = self.model.feature_extract(inputs)
                else:
                    # model(x) returns (logits, features)
                    _, features = self.model(inputs)
                
                all_features.append(features.cpu())
                all_labels.append(labels.cpu())
                
                # Check if we have enough samples
                total_samples = sum(f.size(0) for f in all_features)
                if total_samples >= self.max_samples:
                    break
        
        # Concatenate and trim to max_samples
        self.fixed_features = torch.cat(all_features, dim=0)[:self.max_samples]
        self.fixed_labels = torch.cat(all_labels, dim=0)[:self.max_samples]
        
        print(f'[EarlyStopping] Cached {self.fixed_features.size(0)} samples')
        
        # Reset state
        self.best_margin = -float('inf')
        self.no_improve = 0
        self.history = []
        self.current_epoch = 0
        
    def step(self, tag='epoch'):
        """Compute prototypes and margin, check stopping condition"""
        if self.fixed_features is None:
            raise RuntimeError("Call start() before step()")
        
        # 1. Compute prototypes from exemplars
        prototypes = self._compute_prototypes()
        
        # 2. Compute margins for fixed samples
        mean_margin = self._compute_margin(prototypes)
        
        # Track current epoch
        self.current_epoch += 1
        
        # 3. Check improvement (only count no_improve after min_epochs)
        improved = mean_margin > self.best_margin + self.eps_improve
        
        if improved:
            self.best_margin = mean_margin
            self.no_improve = 0
        elif self.current_epoch > self.min_epochs:
            # Only increment no_improve after min_epochs
            self.no_improve += 1
        
        # 4. Check stopping condition (only after min_epochs)
        should_stop = (self.current_epoch > self.min_epochs) and (self.no_improve >= self.k_patience)
        
        # 5. Record history
        self.history.append((tag, mean_margin))
        
        # 6. Print info
        status = '↑' if improved else '→'
        print(f'[EarlyStopping] {tag}: margin={mean_margin:.4f} (best={self.best_margin:.4f}) '
              f'{status} no_improve={self.no_improve}/{self.k_patience}')
        
        if should_stop:
            print(f'[EarlyStopping] Early stopping triggered at {tag}')
        
        return {
            'mean_margin': mean_margin,
            'best_margin': self.best_margin,
            'no_improve': self.no_improve,
            'stop': should_stop
        }
    
    def _compute_prototypes(self):
        self.model.eval()
        
        # Collect features by class
        class_features = defaultdict(list)
        
        with torch.no_grad():
            for inputs, labels in self.ex_loader:
                inputs = inputs.to(self.device)
                
                # Feature extraction
                if hasattr(self.model, 'feature_extract'):
                    features = self.model.feature_extract(inputs)
                else:
                    _, features = self.model(inputs)
                
                # Group by class
                for feat, label in zip(features, labels):
                    class_features[label.item()].append(feat.cpu())
        
        # Compute mean for each class
        prototypes = {}
        for class_idx, feats in class_features.items():
            if len(feats) > 0:
                prototypes[class_idx] = torch.stack(feats).mean(dim=0)
        
        return prototypes
    
    def _compute_margin(self, prototypes):
        if len(prototypes) < 2:
            # Need at least 2 classes for margin
            return 0.0
        
        # Stack all prototypes (num_classes, feature_dim)
        proto_classes = sorted(prototypes.keys())
        proto_stack = torch.stack([prototypes[c] for c in proto_classes], dim=0)
        proto_stack = proto_stack.to(self.device)
        
        margins = []
        
        # Process fixed features in batches to avoid OOM
        batch_size = 256
        num_samples = self.fixed_features.size(0)
        
        for i in range(0, num_samples, batch_size):
            batch_features = self.fixed_features[i:i+batch_size].to(self.device)
            
            # Compute distances to all prototypes
            # (batch_size, 1, feature_dim) - (1, num_classes, feature_dim)
            # -> (batch_size, num_classes)
            distances = torch.cdist(batch_features, proto_stack.unsqueeze(0).expand(batch_features.size(0), -1, -1))
            distances = distances.squeeze(0) if distances.dim() == 3 else distances
            
            # For each sample, find d1 (min) and d2 (2nd min)
            sorted_dists, _ = torch.sort(distances, dim=1)
            
            if sorted_dists.size(1) >= 2:
                d1 = sorted_dists[:, 0]  # minimum distance
                d2 = sorted_dists[:, 1]  # second minimum distance
                margin = d2 - d1
                margins.append(margin.cpu())
        
        if len(margins) == 0:
            return 0.0
        
        # Compute mean margin
        all_margins = torch.cat(margins, dim=0)
        mean_margin = all_margins.mean().item()
        
        return mean_margin
