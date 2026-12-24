import numpy as np

def patchify_latent(latent: np.ndarray, patch_size: int, proj_weight: np.ndarray = None, proj_bias: np.ndarray = None) -> np.ndarray:
    """
    Convert a latent representation into a sequence of patch tokens
    for a Diffusion Transformer.

    Args:
        latent: Latent tensor of shape (C, H, W)
        patch_size: Size of each square patch (p)
        proj_weight: Optional projection matrix of shape (C*p*p, D)
        proj_bias: Optional projection bias of shape (D,)

    Returns:
        tokens: Array of shape (num_patches, patch_dim) or (num_patches, D)
                if projection is applied
    """
    C, H, W = latent.shape
    P = patch_size
    N = H//P * W//P
    latent_axes_expanded = latent[:, None, :, None, :]
    latent_axes_reshaped = np.reshape(latent_axes_expanded, (C, H//P, P, W//P, P)) 
    latent_axes_transposed = np.transpose(latent_axes_reshaped, (0, 1, 3, 2, 4))

    latent_patches_ch_first = np.reshape(latent_axes_transposed, (C, -1, P, P))
    latent_patches_num_first = np.transpose(latent_patches_ch_first, (1, 0, 2, 3))
    latent_patches = np.reshape(latent_patches_num_first, (N, -1))

    if proj_weight is not None:
        latent_patches = latent_patches @ proj_weight
    if proj_bias is not None:
        latent_patches = latent_patches + proj_bias[None, :] #[1, D]
    
    tokens = latent_patches
    return tokens

