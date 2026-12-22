def get_half_voxel_size(resolution: int) -> float:
    """Returns half the size of a voxel given the resolution of the voxel grid in one dimension."""
    return 1 / resolution # = 0.5 * (2 / resolution)
                          #          |
                          #        size of the volume 

def splitmix64(x: int) -> int:
    # See: https://prng.di.unimi.it/splitmix.c
    MASK = 0xFFFFFFFFFFFFFFFF
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)