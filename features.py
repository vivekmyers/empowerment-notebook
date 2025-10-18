import jax.numpy as jnp

class Discrete:
    def __init__(self, disc):
        self.disc = disc
        self.size = disc ** 2 + 2

    def __call__(self, pos, horizon):
        x, y = self.disc * 1 / (1 + jnp.exp(-pos / horizon))
        x_, y_ = jnp.astype(x, jnp.int32), jnp.astype(y, jnp.int32)
        obs = jnp.zeros([self.size])
        obs = obs.at[x_ + self.disc * y_].set(1)
        obs = obs.at[-2:].set((x - x_, y - y_))
        return obs

class Continuous:
    def __init__(self):
        self.size = 2

    def __call__(self, pos, horizon):
        x, y = pos
        return jnp.array([x, y])
