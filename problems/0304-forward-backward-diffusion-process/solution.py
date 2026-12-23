import numpy as np

def diffusion_process(x_0: np.ndarray, 
                      betas: np.ndarray,
                      timestep: int,
                      forward_noise: np.ndarray,
                      predicted_noise: np.ndarray,
                      backward_noise: np.ndarray = None) -> tuple:
    """
    Implement forward and backward diffusion processes.
    
    Args:
        x_0: Original clean data (any shape)
        betas: Noise schedule array of shape (T,)
        timestep: Current timestep t (1-indexed)
        forward_noise: Noise epsilon for forward diffusion
        predicted_noise: Model's predicted noise for backward diffusion
        backward_noise: Random noise z for stochastic backward step
    
    Returns:
        tuple: (x_t, x_t_minus_1) - noisy and denoised samples
    """

    #forward
    alphas = 1. - betas
    alpha_bars = np.cumprod(alphas)
    t = timestep
    x_t = np.sqrt(alpha_bars[t-1])*x_0 + np.sqrt(1-alpha_bars[t-1])*forward_noise
    
    #backward
    mu = 1 / np.sqrt(alphas[t-1]) * (x_t - (betas[t-1] / np.sqrt(1-alpha_bars[t-1])*predicted_noise)) 
    if t==1:
        x_t_minus_1 = mu
    else:
        sigma_t = np.sqrt(((1-alpha_bars[t-2]) / (1-alpha_bars[t-1]))*betas[t-1])
        x_t_minus_1 = mu + sigma_t*backward_noise   
    
    return (x_t, x_t_minus_1)

