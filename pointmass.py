import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from simple_pytree import Pytree, static_field


@jax.jit
def ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


@jax.jit
def intersect(A, B):
    ax, ay = A
    bx, by = B
    return (ccw(ax, *B) != ccw(ay, *B)) * (ccw(*A, bx) != ccw(*A, by)) > 0


class Features:
    class discrete:
        def __init__(self, disc):
            self.disc = disc
            self.size = disc**2 + 2

        def __call__(self, pos, horizon):
            x, y = self.disc * 1 / (1 + jnp.exp(-pos / horizon))
            x_, y_ = jnp.astype(x, jnp.int32), jnp.astype(y, jnp.int32)
            obs = jnp.zeros([self.size])
            obs = obs.at[x_ + self.disc * y_].set(1)
            obs = obs.at[-2:].set((x - x_, y - y_))
            return obs

    class continuous:
        def __init__(self):
            self.size = 2

        def __call__(self, pos, horizon):
            x, y = pos
            return jnp.array([x, y])


class PointMass(Pytree, mutable=True):
    walls = []
    limits = ((-40, 40), (-40, 40))
    horizon = static_field()
    disc = static_field()
    start = static_field()
    featurize = static_field()
    a_dim = 2

    def __init__(self, featurize=Features.continuous, horizon=70, action_space=16, disc=20, start=(0.0, 0.0)):
        super().__init__()
        self.horizon = horizon
        self.featurize = featurize
        self.disc = disc
        self.start = jnp.array(start)
        self.t = 0
        assert len(start) == 2
        self.pos = jnp.array(start)

    def _get_obs(self):
        return self.featurize(self.pos, self.horizon)

    def _valid(self, pos, next_pos):
        return jnp.sum([intersect(x, (pos, next_pos)) for x in self.walls]) == 0

    @jax.jit
    def step(self, action):
        assert action.shape == (self.a_dim,)
        action_clip = jax.lax.cond(jnp.linalg.norm(action) > 1, lambda x: x / jnp.linalg.norm(x), lambda x: x, action)
        next_pos = self.pos + action_clip
        val = self._valid(self.pos, next_pos)
        self.pos = val * next_pos + (1 - val) * self.pos
        self.t += 1
        done = self.t >= self.horizon
        return self, self._get_obs(), 0, done, {}

    @jax.jit
    def reset(self):
        self.pos = self.start
        self.t = 0
        return self, self._get_obs()

    def render(history, color=None, walls=True):
        if len(history) > 5:
            n_colors = 40
            palette = sns.color_palette("husl", n_colors)
            start = history[5] - self.start if color is None else color
            theta = jnp.arctan2(start[1], start[0])
            idx = int(theta / 2 / jnp.pi * n_colors)
            plt.plot(*jnp.stack(history, axis=1), color=palette[idx])

        if walls:
            for (x, y), (x_, y_) in self.walls:
                plt.plot([x, x_], [y, y_], color="black")


class PointMassMountain(PointMass, Pytree, mutable=True):
    limits = ((-60, 60), (-60, 60))
    walls = [
        ((-60, -60), (-60, 60)),
        ((-60, 60), (60, 60)),
        ((60, 60), (60, -60)),
        ((60, -60), (-60, -60)),
    ]

    def _get_obs(self):
        return self.featurize(self.pos, self.horizon)

    def _height(self, pos):
        x, y = pos
        return (y - jnp.abs(x)) // 10

    @jax.jit
    def step(self, action):
        action_clip = jax.lax.cond(jnp.linalg.norm(action) > 1, lambda x: x / jnp.linalg.norm(x), lambda x: x, action)
        next_pos = self.pos + action_clip
        dz = self._height(next_pos) - self._height(self.pos)
        val = 0 == jnp.sum(jnp.array([intersect(x, (self.pos, next_pos)) for x in self.walls]))
        self.pos = val * next_pos + (1 - val) * self.pos
        done = self.t >= self.horizon
        reward = (dz < 0) + (self._height(self.pos) >= 5) * 10
        return self, self._get_obs(), 0, done, {}

    @jax.jit
    def reset(self, key):
        noise = jax.random.normal(key, 2) * 10
        noise = noise.at[-1].set(jnp.exp(noise[-1] * 4).clip(0, 40))
        self.pos = self.start - noise
        self.t = 0
        return self, self._get_obs()

    def render(self, history, color=None, walls=True):
        n_colors = 40
        palette = sns.color_palette("husl", n_colors)
        start = history[5] - self.start if color is None else color
        theta = jnp.arctan2(start[1], start[0])
        idx = int(theta / 2 / jnp.pi * n_colors)

        color_end = palette[idx]
        palette_gradient = sns.light_palette(color_end, n_colors=len(history), input="rgb")
        segments = np.stack([history[:-1], history[1:]], axis=1)
        colors = np.array(palette_gradient)
        lc = matplotlib.collections.LineCollection(segments, linewidth=4, colors=colors)

        plt.gca().add_collection(lc)
        plt.gca().autoscale()
        plt.gca().set_aspect("equal")
        plt.gca().axis("off")
        plt.xlim(self.limits[0])
        plt.ylim(self.limits[1])
        plt.tight_layout()

        if walls:
            render_bounds = 70
            for (x, y), (x_, y_) in self.walls:
                plt.plot([x, x_], [y, y_], color="black")
            for i in range(-10, 10):
                shade = "#222222"
                plt.plot(
                    [0, -render_bounds],
                    jnp.array([0, render_bounds]) + 10 * i,
                    linestyle="dashed",
                    color=shade,
                    linewidth=1,
                )
                plt.plot(
                    [0, render_bounds],
                    jnp.array([0, render_bounds]) + 10 * i,
                    linestyle="dashed",
                    color=shade,
                    linewidth=1,
                )
                plt.plot(
                    [-render_bounds, 0, render_bounds],
                    jnp.array([render_bounds, 0, render_bounds]) + 10 * i + 0.7,
                    linestyle="solid",
                    color=shade,
                    linewidth=1,
                )
                plt.plot([0, 0], jnp.array([0, 0.7]) + 10 * i + 0.7, linestyle="solid", color=shade, linewidth=1)


class PointMassGraded(PointMass, Pytree, mutable=True):
    walls = []
    limits = ((-60, 60), (-60, 60))

    def _get_obs(self):
        return self.featurize(self.pos, self.horizon)

    def _height(self, pos):
        x, y = pos
        return (y + jnp.abs(x)) // 10

    @jax.jit
    def step(self, action):
        action_clip = jax.lax.cond(jnp.linalg.norm(action) > 1, lambda x: x / jnp.linalg.norm(x), lambda x: x, action)
        next_pos = self.pos + action_clip
        dz = self._height(next_pos) - self._height(self.pos)
        val = (0 == jnp.sum(jnp.array([intersect(x, (self.pos, next_pos)) for x in self.walls]))) * (dz >= 0)
        self.pos = val * next_pos + (1 - val) * self.pos
        done = self.t >= self.horizon
        return self, self._get_obs(), 0, done, {}

    @jax.jit
    def reset(self, key):
        noise = jax.random.normal(key, 2) * 10
        noise = noise.at[-1].set(jnp.exp(noise[-1] * 4).clip(0, 40))
        self.pos = self.start - noise
        self.t = 0
        return self, self._get_obs()

    def render(self, history, color=None, walls=True):
        n_colors = 40
        palette = sns.color_palette("husl", n_colors)
        start = history[5] - self.start if color is None else color
        theta = jnp.arctan2(start[1], start[0])
        idx = int(theta / 2 / jnp.pi * n_colors)

        color_end = palette[idx]
        palette_gradient = sns.light_palette(color_end, n_colors=len(history), input="rgb")
        segments = np.stack([history[:-1], history[1:]], axis=1)
        colors = np.array(palette_gradient)
        lc = matplotlib.collections.LineCollection(segments, linewidth=4, colors=colors)

        plt.gca().add_collection(lc)
        plt.gca().autoscale()
        plt.gca().set_aspect("equal")
        plt.gca().axis("off")
        plt.xlim(self.limits[0])
        plt.ylim(self.limits[1])
        plt.tight_layout()

        if walls:
            render_bounds = 90
            for (x, y), (x_, y_) in self.walls:
                plt.plot([x, x_], [y, y_], color="black")
            for i in range(-10, 10):
                shade = "#222222"
                plt.plot(
                    [0, -render_bounds],
                    jnp.array([0, -render_bounds]) + 10 * i,
                    linestyle="dashed",
                    color=shade,
                    linewidth=1,
                )
                plt.plot(
                    [0, render_bounds],
                    jnp.array([0, -render_bounds]) + 10 * i,
                    linestyle="dashed",
                    color=shade,
                    linewidth=1,
                )
                plt.plot(
                    [-render_bounds, 0, render_bounds],
                    jnp.array([-render_bounds, 0, -render_bounds]) + 10 * i - 0.7,
                    linestyle="solid",
                    color=shade,
                    linewidth=1,
                )
                plt.plot([0, 0], jnp.array([0, 0.7]) + 10 * i - 0.7, linestyle="solid", color=shade, linewidth=1)


class PointMassRooms(PointMass):
    limits = ((-40, 40), (-40, 40))
    walls = [
        ((5, 5), (30, 5)),
        ((5, 5), (5, 18)),
        ((5, 25), (5, 30)),
        ((30, 5), (30, 30)),
        ((5, 30), (30, 30)),
    ]


class PointMassClosed(PointMass):
    limits = ((-40, 40), (-40, 40))
    walls = [
        ((5, 5), (30, 5)),
        ((5, 5), (5, 18)),
        ((5, 25), (5, 30)),
        ((30, 5), (30, 30)),
        ((5, 30), (30, 30)),
        ((-35, -35), (-35, 35)),
        ((-35, 35), (35, 35)),
        ((35, 35), (35, -35)),
        ((35, -35), (-35, -35)),
    ]


class PointMassSlits(PointMass):
    limits = ((-40, 40), (-40, 40))
    walls = [  # ((8,-1.5), (8,1.5)), ((-1.5,8),(1.5,8)), ((-8,-1.5), (-8,1.5)), ((-1.5,-8),(1.5,-8)),
        ((-35, -35), (-35, 35)),
        ((-35, 35), (35, 35)),
        ((35, 35), (35, -35)),
        ((35, -35), (-35, -35)),
    ]


class PointMassGrid(PointMass):
    limits = ((-3, 70), (-3, 70))
    walls = [((-1, -1), (-1, 100)), ((-1, -1), (100, -1))]


class PointMassSlitsDiag(PointMass):
    limits = ((-40, 40), (-40, 40))
    walls = [  # ((8,-1.5), (8,1.5)), ((-1.5,8),(1.5,8)), ((-8,-1.5), (-8,1.5)), ((-1.5,-8),(1.5,-8)),
        ((-35, -35), (-35, 35)),
        ((-35, 35), (35, 35)),
        ((35, 35), (35, -35)),
        ((35, -35), (-35, -35)),
        ((0, 25), (25, 0)),
    ]


class Block:
    def __init__(self, x, y, sep=13, width=5):
        self.coord = (x, y)
        self.center = (x * sep + sep / 2, y * sep + sep / 2)
        self.width = width
        self.vtx = [
            (self.center[0] + i * width, self.center[1] + j * width) for i, j in zip([-1, -1, 1, 1], [-1, 1, 1, -1])
        ]

    def draw(self):
        if len(self.vtx) > 1:
            return [(a, b) for a, b in zip(self.vtx, self.vtx[1:] + self.vtx[:1])]
        else:
            return []

    def meld(self, other):
        vtx = [self.vtx.pop(0)]
        while len(self.vtx) and len(other.vtx):
            d1 = jnp.linalg.norm(jnp.array(self.vtx[0]) - jnp.array(vtx[-1]))
            d2 = jnp.linalg.norm(jnp.array(other.vtx[0]) - jnp.array(vtx[-1]))
            vtx.append((self if d1 <= d2 else other).vtx.pop(0))
        vtx.extend(self.vtx + other.vtx)
        other.vtx = []
        self.vtx = vtx


class PointMassMaze(PointMass):
    limits = ((-40, 40), (-40, 40))
    walls = []

    blocks = [Block(i, j) for i in range(-5, 5) for j in range(-5, 5)]

    for block in blocks:
        walls.extend(block.draw())
