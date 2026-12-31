def blend(picture: list[float], noise: list[float], noise_weight: float):
    # picture, noise: 16 pixels each, both spread 1, unrelated
    # noise_weight: 0 = all picture, 1 = all noise; the noise goes in times this
    # return the 16 blended pixels, still spread 1
    return [(1 - noise_weight**2) ** 0.5 * p + noise_weight * n for p, n in zip(picture, noise)]
