import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(123)

# synthetic data,
n_examples = 200
s = 0.05                      # noise sd

# latent state setup 
grid_size = 16
d = grid_size**2 # latent dimension
rows, cols = np.mgrid[0:grid_size, 0:grid_size]

# observed data setup (obs_size x obs_size grid, flattened to k, lower-dimensional than latent: k < d)
obs_size = 8                  # try 4, 8, 16 (divisors of grid_size)
k = obs_size**2 # observed data dimension
block = grid_size // obs_size # latent pixels per scan pixel, per side

# encode a low-sensitivity region on the grid
low_sensitivity_region = ((rows - 11.5)/2.5)**2 + ((cols - 7.5)/5.0)**2 <= 1