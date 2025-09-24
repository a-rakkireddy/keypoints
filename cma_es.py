"""
CMA-ES (Covariance Matrix Adaptation Evolution Strategy) implementation
"""

import torch
import torch.nn as nn
from math import log, floor, sqrt
import numpy as np


# Global configuration (can be set by config loading)
_config = {
    'cma_algo': 'fast',
    'cma_step_mode': 'auto',
    'cma_step_decay': 0.001,
    'cma_initial_step_size': 0.5,
    'cma_samples': 16,
    'cma_oversample': 512,
}

# Global CMA-ES instance for stateful operations
_global_cma = None


def configure(config_dict):
    """Configure global CMA-ES parameters"""
    global _config, _global_cma
    _config.update(config_dict)
    _global_cma = None  # Reset instance to pick up new config


def get_cma_instance(dimension=None):
    """Get or create the global CMA-ES instance"""
    global _global_cma
    if _global_cma is None and dimension is not None:
        if _config['cma_algo'] == 'fast':
            _global_cma = FastCovarianceMatrixAdaptation(dimension, _config)
        elif _config['cma_algo'] == 'naive':
            _global_cma = NaiveCovarianceMatrixAdaptation(dimension, _config)
        else:
            _global_cma = FastCovarianceMatrixAdaptation(dimension, _config)
    return _global_cma


def sample(*args):
    """
    Simple sample function for action sampling or CMA-ES sampling
    
    If called without arguments, returns a random action for Atari games.
    If called with CMA-ES parameters, performs CMA-ES sampling.
    """
    if len(args) == 0:
        # Simple random action sampling for Atari (0-5 actions typically)
        return np.random.randint(0, 6)
    elif len(args) == 5:
        # CMA-ES sampling: sample(samples, step_size, mean, b, d)
        samples, step_size, mean, b, d = args
        
        # Generate random samples from standard normal distribution
        z = torch.randn(samples, mean.shape[0])
        
        # Transform samples using the covariance matrix decomposition
        # s = mean + step_size * B * D * z
        s = mean.unsqueeze(0) + step_size * torch.matmul(torch.matmul(b, d), z.t()).t()
        
        return s, z
    else:
        raise ValueError(f"Invalid number of arguments: {len(args)}")


class CovarianceMatrixAdaptation:
    """Base class for CMA-ES algorithms"""
    
    def __init__(self, dimension, config=None):
        if config is None:
            config = _config
            
        self.dimension = dimension
        self.config = config
        self.mean = torch.zeros(dimension)
        self.step_size = config.get('cma_initial_step_size', 1.0)
        self.step_decay = config.get('cma_step_decay', 0.001)
        self.step_mode = config.get('cma_step_mode', 'auto')
        self.oversample = config.get('cma_oversample', 512)
        
        self.b = torch.eye(dimension)  # Eigenvectors
        self.d = torch.eye(dimension)  # Eigenvalues (diagonal)
        self.c = torch.eye(dimension)  # Covariance matrix
        
        # CMA-ES parameters - use config if available, otherwise default
        if 'cma_samples' in config:
            self.samples = config['cma_samples']
        else:
            self.samples = 4 + floor(3 * log(dimension))
        self.mu = self.samples // 2
        
        # Weights for selection
        weights = log(self.mu + 0.5) + torch.linspace(1, self.mu, self.mu).log()
        self.weights = torch.flip(weights, dims=(0,)) / weights.sum()
        
        # Effective selection mass
        self.mueff = self.weights.sum() ** 2 / (self.weights ** 2).sum()
        
        # Adaptation parameters
        self.cmu = self.mueff / dimension ** 2
        self.cc = 4.0 / (dimension + 4.0)
        self.cs = (self.mueff + 2.0) / (dimension + self.mueff + 3.0)
        self.c1 = 2.0 / ((dimension + 1.3) ** 2 + self.mueff)
        self.damps = 1.0 + 2.0 * max(0, sqrt((self.mueff - 1.0) / (dimension + 1.0)) - 1.0) + self.cs
        
        # Evolution paths
        self.pc = torch.zeros(dimension)
        self.ps = torch.zeros(dimension)
        
        # Expectation of ||N(0,I)||
        self.chiN = sqrt(dimension) * (1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension ** 2))
        
    def sample_population(self):
        """Sample a population of candidate solutions"""
        return sample(self.samples, self.step_size, self.mean, self.b, self.d)
    
    def update(self, solutions, fitness_values):
        """Update the distribution parameters based on selected solutions"""
        # Sort by fitness and select the best
        indices = torch.argsort(fitness_values, descending=True)
        selected_indices = indices[:self.mu]
        
        selected_solutions = solutions[selected_indices]
        
        # Update mean
        old_mean = self.mean.clone()
        self.mean = torch.sum(selected_solutions * self.weights.unsqueeze(1), dim=0)
        
        return self.mean


class FastCovarianceMatrixAdaptation(CovarianceMatrixAdaptation):
    """Fast implementation of CMA-ES"""
    
    def __init__(self, dimension, config=None):
        super().__init__(dimension, config)
        
    def update(self, solutions, fitness_values):
        """Fast update implementation"""
        mean = super().update(solutions, fitness_values)
        
        # Simple covariance update for fast implementation
        selected_indices = torch.argsort(fitness_values, descending=True)[:self.mu]
        selected_solutions = solutions[selected_indices]
        
        # Center the solutions
        centered = selected_solutions - self.mean.unsqueeze(0)
        
        # Update covariance matrix
        weighted_cov = torch.zeros_like(self.c)
        for i, sol in enumerate(centered):
            weighted_cov += self.weights[i] * torch.outer(sol, sol)
        
        # Smooth update
        self.c = (1.0 - self.cmu) * self.c + self.cmu * weighted_cov
        
        # Eigendecomposition
        eigenvalues, eigenvectors = torch.symeig(self.c, eigenvectors=True)
        self.d = torch.diag(torch.sqrt(torch.clamp(eigenvalues, min=1e-8)))
        self.b = eigenvectors
        
        # Step size adaptation
        if self.step_mode == 'auto':
            # Adaptive step size based on success rate
            avg_fitness = torch.mean(fitness_values[selected_indices])
            if hasattr(self, '_prev_fitness'):
                if avg_fitness > self._prev_fitness:
                    self.step_size *= (1.0 + self.step_decay)
                else:
                    self.step_size *= (1.0 - self.step_decay)
            self._prev_fitness = avg_fitness
            
            # Keep step size in reasonable bounds
            self.step_size = torch.clamp(torch.tensor(self.step_size), 0.01, 10.0).item()
        
        return mean


class NaiveCovarianceMatrixAdaptation(CovarianceMatrixAdaptation):
    """Naive implementation of CMA-ES"""
    
    def __init__(self, dimension, config=None):
        super().__init__(dimension, config)
        
    def update(self, solutions, fitness_values):
        """Naive update implementation"""
        mean = super().update(solutions, fitness_values)
        
        # Simple implementation - just update the step size
        selected_indices = torch.argsort(fitness_values, descending=True)[:self.mu]
        selected_solutions = solutions[selected_indices]
        
        # Calculate variance of selected solutions
        variance = torch.var(selected_solutions, dim=0).mean()
        
        # Step size adaptation
        if self.step_mode == 'auto':
            # Adjust step size based on variance and fitness improvement
            avg_fitness = torch.mean(fitness_values[selected_indices])
            if hasattr(self, '_prev_fitness'):
                if avg_fitness > self._prev_fitness:
                    self.step_size *= (1.0 + self.step_decay)
                else:
                    self.step_size *= (1.0 - self.step_decay)
            else:
                # Fallback to variance-based adaptation
                if variance > 1.0:
                    self.step_size *= 1.1
                else:
                    self.step_size *= 0.9
            self._prev_fitness = avg_fitness
        else:
            # Fallback variance-based adaptation
            if variance > 1.0:
                self.step_size *= 1.1
            else:
                self.step_size *= 0.9
            
        # Keep step size reasonable
        self.step_size = torch.clamp(torch.tensor(self.step_size), 0.01, 10.0).item()
        
        return mean


# Utility functions for testing and debugging
def test_sample():
    """Test the sample function"""
    # Test simple sampling
    action = sample()
    print(f"Random action: {action}")
    
    # Test CMA-ES sampling
    samples_count = 10
    step_size = 1.0
    mean = torch.zeros(2)
    b = torch.eye(2)
    d = torch.eye(2)
    
    solutions, z = sample(samples_count, step_size, mean, b, d)
    print(f"CMA-ES solutions shape: {solutions.shape}")
    print(f"Z values shape: {z.shape}")


def test_configuration():
    """Test the configuration system"""
    # Test with config parameters like those in config files
    test_config = {
        'cma_algo': 'fast',
        'cma_step_mode': 'auto',
        'cma_step_decay': 0.001,
        'cma_initial_step_size': 0.5,
        'cma_samples': 12,
        'cma_oversample': 512,
    }
    
    configure(test_config)
    cma = get_cma_instance(dimension=2)
    print(f"CMA algorithm: {cma.config['cma_algo']}")
    print(f"Initial step size: {cma.step_size}")
    print(f"Samples: {cma.samples}")
    
    # Test naive algorithm
    test_config['cma_algo'] = 'naive'
    configure(test_config)
    cma = get_cma_instance(dimension=2)
    print(f"Switched to {cma.config['cma_algo']} algorithm")


if __name__ == "__main__":
    test_sample()
    print("\n" + "="*50 + "\n")
    test_configuration()
