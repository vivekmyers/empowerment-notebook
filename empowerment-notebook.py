import logging
import os
import signal
from collections import defaultdict
from functools import partial

import haiku as hk
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import seaborn as sns
import tqdm
import tyro
from scipy.ndimage import gaussian_filter1d
from simple_pytree import Pytree, dataclass, static_field

import __main__ as main
import features
import pointmass


print("JAX Devices: ", jax.devices())

# |%%--%%| <Bsttx8fsCW|tllpdy94LD>


sampled_actions = jax.random.normal(jax.random.key(0), (1000, 2))


# |%%--%%| <tllpdy94LD|ptUzut8Zxj>


@dataclass
class Args:
    repr_dim: int = 16
    margin: float = 0.05
    lam0: float = 1.0
    gamma: float = 0.8
    batch_size: int = 256
    bc_coef: float = 1e-2
    tau: float = 0.99
    lr: float = 1e-3
    dual_lr: float = 0.01
    traj_avg_len: int = 200
    num_train_traj: int = 200
    traj_max_len: int = 500
    traj_min_len: int = 5
    eval_steps: int = 2000
    step_noise: float = 1.0
    step_speed: float = 1.5
    obs_noise: float = 0.2
    succ_thresh: float = 2.0
    metric: str = "mrn"
    seed: int = 0
    name: str = "cmd"


if hasattr(main, "__file__"):
    args = tyro.cli(Args)
else:
    args = Args()


key = jax.random.key(0)


# |%%--%%| <ptUzut8Zxj|HkbkYsrtYr>


eps = 1e-6

env = pointmass.PointMassGraded(featurize=features.Continuous())


# pointmaze that constrains actions to be along the paths in the dataset
# env selects next state from set pre-selected above closest to the normalized action vector
def normalize(x):
    return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + eps)


@partial(jax.jit, static_argnames="steps")
def random_rollout(env, key, steps):
    key, subkey = jax.random.split(key)
    env, obs = env.reset(key=subkey)
    key, subkey = jax.random.split(key)
    returns = 0
    time = 0
    ended = False
    path = [obs]

    def scan_fn(carry, i):
        env, obs, returns, ended, key, time = carry
        key, subkey = jax.random.split(key)
        action = jax.random.normal(subkey, (2,))
        env, next_obs, reward, done, info = env.step(action)
        returns += (1 - ended) * reward
        ended |= done
        time = time + (1 - ended)
        return (env, next_obs, returns, ended, key, time), (obs, action)

    carry, path = jax.lax.scan(scan_fn, (env, obs, returns, ended, key, time), None, length=steps)
    _, _, returns, _, key, time = carry
    obs, acts = path

    return returns, time, obs, acts


@partial(jax.jit, static_argnames="steps")
def rollout_policy(env, params, key, s, steps):
    env, obs = env.reset(key)
    succ = 0
    rets = 0
    ended = False
    path = [obs]

    def scan_fn(carry, i):
        env, obs, succ, rets, ended = carry
        action = policy_fn.apply(params, obs)
        next_obs, reward, done, info = env.step(action)
        succ += (1 - ended) * reward
        ended |= done
        rets += ended
        return (env, next_obs, succ, rets, ended), obs

    carry, path = jax.lax.scan(scan_fn, (env, obs, succ, rets, ended), None, length=steps)
    _, _, succ, rets, _ = carry

    return succ, rets, path


def evaluation_rollout(params, key, steps):
    key, subkey = jax.random.split(key)
    env, start = env.reset(subkey)
    succ, rewards, path = rollout_policy(params, key, start, steps)
    return succ, rewards


# evaluate policy with given params across n rollouts in random PointMaze envs
@partial(jax.jit, static_argnames=("n", "steps"))
def evaluate(params, seed=0, n=1500, steps=args.eval_steps):
    key = jax.random.key(seed)
    keys = jax.random.split(key, n)
    succ, returns = jax.vmap(evaluation_rollout, in_axes=(None, 0, None))(params, keys, steps)
    return jnp.mean(succ), jnp.mean(returns)


# |%%--%%| <HkbkYsrtYr|hoGGcH8kss>

### generate training data


min_len = args.traj_min_len
max_len = args.traj_max_len
avg_len = args.traj_avg_len
num_train_traj = args.num_train_traj
keys = jax.random.split(key, num_train_traj)

rets, times, trajs, acts = jax.vmap(random_rollout, in_axes=(None, 0, None))(env, keys, max_len)
lens = jax.random.geometric(key, 1 / avg_len, shape=(num_train_traj,))


print("random rollout score:", np.mean(rets))

ds_obs = []
ds_last = []
ds_acts = []
for traj, act, l in tqdm.tqdm(list(zip(trajs, acts, lens))):
    l = jnp.clip(l, min_len, max_len - 1)
    ds_obs.append(traj[: l + 1])
    ds_last.append(len(ds_obs) - 1 + jnp.arange(l + 1))
    ds_acts.append(act[:l])

ds_obs = jnp.concatenate(ds_obs, axis=0)
ds_last = jnp.concatenate(ds_last, axis=0)
ds_acts = jnp.concatenate(ds_acts, axis=0)

# jnp.concatenate([t[: l + 1] for t, l in zip(trajs, lens)], axis=0)
# ds_last = dataset[1] + jnp.arange(len(dataset[1]))
# ds_acts = dataset[4]

# |%%--%%| <hoGGcH8kss|5fq8qwGyOV>


plt.figure(figsize=(10, 10))
for traj in trajs[:20]:
    env.render(traj)
plt.axis("off")
plt.tight_layout()
plt.show()


# |%%--%%| <5fq8qwGyOV|ZncO0syrGj>

### functions for training

eps = 1e-6


def featurize_state(z):
    # X = jnp.linspace(-60, 60, 20)
    # Y = jnp.linspace(-60, 60, 20)
    # x, y = z[..., 0], z[..., 1]
    # x_ = x[..., None] + X
    # y_ = y[..., None] + Y
    # z_ = jnp.concatenate([x_, y_], axis=-1)
    # z_ = jnp.tanh(z_ / 5)
    # return z_
    return z


@hk.without_apply_rng
@hk.transform
def critic_fn(s, a, g):
    s = featurize_state(s)
    g = featurize_state(g)
    a = normalize(a)
    critic_fn = hk.nets.MLP(output_sizes=[64, 64, 64, 1], activation=jax.nn.swish)
    q_vals = critic_fn(jnp.concatenate([s, a, g], axis=-1))
    return q_vals


@hk.without_apply_rng
@hk.transform
def scalar_fn(x):
    x = featurize_state(x)
    scalar_fn = hk.nets.MLP(output_sizes=[64, 64, 64, 1], activation=jax.nn.swish)
    vals = scalar_fn(x).squeeze(axis=-1)
    return vals


def max_metric(x, y):
    h_fn = hk.nets.MLP(output_sizes=[32, 32, repr_dim], activation=jax.nn.swish)
    h1 = h_fn(x)
    h2 = h_fn(y)
    diffs = jax.nn.relu(h1 - h2)
    return diffs.max(axis=-1)


def soft_metric(x, y):
    h_fn = hk.nets.MLP(output_sizes=[32, 32, repr_dim], activation=jax.nn.swish)
    h1 = h_fn(x)
    h2 = h_fn(y)
    diffs = jax.nn.relu(h1 - h2)
    return jnp.sum(diffs * jax.nn.softmax(diffs, axis=-1), axis=-1)


def mrn_metric(x, y):
    h_fn = hk.nets.MLP(output_sizes=[64, 64, 64, repr_dim], activation=jax.nn.swish)
    g_fn = hk.nets.MLP(output_sizes=[64, 64, 64, repr_dim], activation=jax.nn.swish)
    h1 = h_fn(x)
    h2 = h_fn(y)
    g1 = g_fn(x)
    g2 = g_fn(y)
    diffs = jax.nn.relu(h1 - h2)
    d_asym = diffs.max(axis=-1)
    d_sym = jnp.sqrt(jnp.sum(jnp.square(g1 - g2) + eps, axis=-1) + eps)
    return d_asym + d_sym


def iqe_metric(x, y):
    h_fn = hk.nets.MLP(output_sizes=[64, 64, 64, 256], activation=jax.nn.swish)
    alpha_raw = hk.get_parameter("alpha", shape=(1,), init=jnp.zeros)
    alpha = jax.nn.sigmoid(alpha_raw)
    x = h_fn(x)
    y = h_fn(y)
    reshape = (32, 8)
    x = jnp.reshape(x, (*x.shape[:-1], *reshape))
    y = jnp.reshape(y, (*y.shape[:-1], *reshape))
    valid = x < y
    D = x.shape[-1]
    xy = jnp.concatenate(jnp.broadcast_arrays(x, y), axis=-1)
    ixy = xy.argsort(axis=-1)
    sxy = jnp.take_along_axis(xy, ixy, axis=-1)
    neg_inc_copies = jnp.take_along_axis(valid, ixy % D, axis=-1) * jnp.where(ixy < D, -1, 1)
    neg_inp_copies = jnp.cumsum(neg_inc_copies, axis=-1)
    neg_f = (neg_inp_copies < 0) * (-1.0)
    neg_incf = jnp.concatenate([neg_f[..., :1], neg_f[..., 1:] - neg_f[..., :-1]], axis=-1)
    components = (sxy * neg_incf).sum(-1)
    result = alpha * components.mean(axis=-1) + (1 - alpha) * components.max(axis=-1)
    return result


# |%%--%%| <ZncO0syrGj|8F5Kh20H7I>

# loss functions

stopgrad = jax.lax.stop_gradient


# dot prod dissimilarity for CRL
def rep_diff(phi, psi):
    return jnp.mean(phi * psi, axis=-1)


# |%%--%%| <8F5Kh20H7I|z0F30j5yma>


a_dim = env.a_dim


@dataclass
class Batch(Pytree):
    state: jnp.ndarray
    next_state: jnp.ndarray
    future_state: jnp.ndarray
    action: jnp.ndarray
    next_action: jnp.ndarray
    future_action: jnp.ndarray


class EmpowermentAgent(Pytree, mutable=True):
    phi_fn = static_field()
    psi_fn = static_field()
    policy_fn = static_field()

    s_dim: int = static_field()
    repr_dim: int = static_field()
    z_dim: int = static_field()

    @staticmethod
    @hk.without_apply_rng
    @hk.transform
    def phi_fn(s, a):
        # s = featurize_state(s)
        s = jax.nn.swish(hk.Linear(48)(s))
        a = jax.nn.swish(hk.Linear(16)(a))
        x = jnp.concatenate([s, a], axis=-1)
        phi_fn = hk.nets.MLP(output_sizes=[64, 64, 64, repr_dim], activation=jax.nn.swish)
        phi = phi_fn(x)
        return phi

    @staticmethod
    @hk.without_apply_rng
    @hk.transform
    def psi_fn(s):
        # s = featurize_state(s)
        s = jax.nn.swish(hk.Linear(64)(s))
        psi_fn = hk.nets.MLP(output_sizes=[64, 64, 64, repr_dim], activation=jax.nn.swish)
        psi = psi_fn(s)
        return psi

    @staticmethod
    @hk.without_apply_rng
    @hk.transform
    def policy_fn(s):
        h_fn = hk.nets.MLP(output_sizes=[64, 64, 64, a_dim], activation=jax.nn.swish)
        actions = h_fn(s)
        return actions

    def __init__(self, key, state, z_dim):
        keys = hk.PRNGSequence(key)
        a0 = jnp.zeros((a_dim,))
        assert len(state.shape) == 1
        self.phi = jax.vmap(lambda x: self.phi_fn.init(rng=x, s=state, a=a0))(jax.random.split(next(keys), z_dim))
        self.psi = self.psi_fn.init(rng=key, s=state)
        self.pi = jax.vmap(lambda x: self.policy_fn.init(rng=x, s=state))(jax.random.split(next(keys), z_dim))

        self.s_dim = state.shape[-1]
        self.repr_dim = repr_dim
        self.z_dim = z_dim

    @jax.jit
    def sample_batch(self, key):
        key, rng1, rng2 = jax.random.split(key, 3)
        i = jax.random.randint(rng1, shape=(batch_size,), minval=0, maxval=num_tran - 1)
        horizon = ds_last[i] - i
        max_horizon = max_episode_steps
        probs = gamma ** jnp.tile(jnp.arange(max_horizon)[None], (batch_size, 1))
        log_probs = jnp.log(probs)
        delta = jax.random.categorical(key=rng2, logits=log_probs)
        delta = jnp.minimum(delta, horizon)
        clip_delta = jnp.minimum(delta, 1)
        state = ds_obs[i]
        future_state = ds_obs[i + delta]
        next_state = ds_obs[i + clip_delta]
        action = ds_acts[i]
        next_action = ds_acts[i + clip_delta]
        future_action = ds_acts[i + delta]

        key, rng1, rng2 = jax.random.split(key, 3)
        noise1 = jax.random.normal(rng1, (batch_size, 2)) * args.obs_noise
        noise2 = jax.random.normal(rng2, (batch_size, 2)) * args.obs_noise
        state = state + noise1
        future_state = future_state + noise2
        assert state.shape == future_state.shape == next_state.shape
        return key, Batch(
            state,
            next_state,
            future_state,
            action,
            next_action,
            future_action,
        )

    def emp(self, params, key, s, a, K=100):
        """
        compute EΔ at state s for actions a1...a_nZ
        Args:
            params: phi parameters
            key: jax random key
            s: (s_dim,) state
            a: (nZ, a_dim) actions
            K: number of samples for estimating EΔ
        Returns:
            edelta: EΔ value (scalar)
        """
        a0 = jnp.zeros_like(a)

        phi = jax.vmap(lambda phi, a: self.phi_fn.apply(phi, s, a))(params, a)  # (nZ, repr_dim)
        phi0 = jax.vmap(lambda phi, a: self.phi_fn.apply(phi, s, a))(params, a0)  # (nZ, repr_dim)

        psi = jax.random.normal(key, (K, self.repr_dim))  # (K, repr_dim)
        psi = psi / (jnp.linalg.norm(psi, axis=-1, keepdims=True) + eps)
        logQ = jnp.einsum("zr,kr->kz", phi, psi)  # (K, nZ)
        logV = jnp.einsum("zr,kr->kz", phi0, psi)  # (K, nZ)
        logQ = logQ - jax.nn.logsumexp(logQ, axis=0, keepdims=True)
        logV = logV - jax.nn.logsumexp(logV, axis=0, keepdims=True)
        D = jnp.eye(self.z_dim)[None]  # (1, nZ, nZ)
        logM = logQ[:, :, None] * D + logV[:, :, None] * (1 - D)  # (K, nZ, nZ)
        edelta = jnp.exp(logM) * (logM - jax.nn.logsumexp(logM, axis=1, keepdims=True) + jnp.log(K))  # (K, nZ, nZ)
        edelta = jnp.sum(edelta, axis=0).mean()
        return edelta

    @jax.jit
    def loss(self, key, batch: Batch):
        key, subkey = jax.random.split(key)

        x0 = batch.state
        bs = x0.shape[0]
        x1 = batch.next_state
        xT = batch.future_state
        a0 = batch.action
        nZ = self.z_dim
        stopgrad = jax.lax.stop_gradient

        actions = jax.vmap(lambda pi: self.policy_fn.apply(pi, x0), out_axes=1)(self.pi)  # (bs, nZ, a_dim)
        keys = jax.random.split(key, bs)
        edelta = jax.vmap(lambda key, x, a: self.emp(stopgrad(self.phi), key, x, a))(keys, x0, actions)  # (bs,)

        def compute_values(s, sp, a=None):
            if a is None:
                a = jnp.zeros((bs, nZ, a_dim))
            elif a.shape == (bs, a_dim):
                a = jnp.tile(a[:, None, :], (1, nZ, 1))
            assert a.shape == (bs, nZ, a_dim)
            phi = jax.vmap(self.phi_fn.apply, in_axes=(0, None, 1), out_axes=1)(self.phi, s, a)  # (bs, nZ, repr_dim)
            psi = self.psi_fn.apply(self.psi, sp)  # (bs, repr_dim)
            psi = psi / (jnp.linalg.norm(psi, axis=-1, keepdims=True) + eps)
            logQ = jnp.einsum("szr,sr->sz", phi, psi)  # (bs, nZ)
            logQ = logQ - jax.nn.logsumexp(logQ, axis=0, keepdims=True)
            return logQ

        logQ = compute_values(x0, xT, a0)  # (bs, nZ)
        logQa = compute_values(x0, xT, actions)  # (bs, nZ)
        logV = compute_values(x0, xT)  # (bs, nZ)
        logV1 = compute_values(x1, xT)  # (bs, nZ)
        logVi = compute_values(x0, x0)  # (bs, nZ)
        logQi = compute_values(x0, x0, actions)  # (bs, nZ)

        psi_reg = (jnp.mean(jnp.square(self.psi_fn.apply(self.psi, x0))) - repr_dim) ** 2

        def linex_loss(log_val, log_val_next, discount):
            t = 5
            delta = log_val - log_val_next
            mask = delta > t
            delta_clipped = jnp.where(mask, t, delta)
            divergence = jnp.where(mask, delta, discount * jnp.exp(delta_clipped) - log_val)
            return divergence

        Qback = linex_loss(logQ, logV1, 1.0)
        Vback = linex_loss(logV, logQa, args.gamma)
        Vi_back = linex_loss(logVi, jnp.logaddexp(logQi, jnp.log((1 - args.gamma) / args.gamma)), args.gamma)

        edelta_loss = -jnp.mean(edelta)
        Qloss = jnp.mean(Qback)
        Vloss = jnp.mean(Vback + Vi_back)

        # empowerment loss
        loss = edelta_loss + Qloss + Vloss + 1e-3 * psi_reg

        metrics = dict(
            empowerment_loss=edelta_loss,
            Q_loss=Qloss,
            V_loss=Vloss,
            psi_reg=psi_reg,
            phi_norm=jnp.mean(jnp.array([jnp.linalg.norm(x) for x in jax.tree.leaves(self.phi)])),
            psi_norm=jnp.mean(jnp.array([jnp.linalg.norm(x) for x in jax.tree.leaves(self.psi)])),
            pi_norm=jnp.mean(jnp.array([jnp.linalg.norm(x) for x in jax.tree.leaves(self.pi)])),
        )

        return loss, metrics


# metric distillation (ours) loss
# uses contrastive features learned by crl_loss
@hk.without_apply_rng
@hk.transform
def metric_fn(s, a, g, a_):
    s = featurize_state(s)
    g = featurize_state(g)
    a = jnp.repeat(normalize(a), s.shape[-1] // 2, axis=-1)
    a_ = jnp.repeat(normalize(a_), s.shape[-1] // 2, axis=-1)
    sa = jnp.concatenate([s, a], axis=-1)
    ga = jnp.concatenate([g, a_], axis=-1)
    return _metric_fn(sa, ga)


# |%%--%%| <z0F30j5yma|0kmuyUuRP8>

### initialize params and optimizer
repr_dim = args.repr_dim
x_dim = 2
max_episode_steps = max_len
eps = 1e-6

_metric_fn = dict(
    max=max_metric,
    soft=soft_metric,
    mrn=mrn_metric,
    iqe=iqe_metric,
)[args.metric]


lam0 = args.lam0
margin = args.margin
gamma = args.gamma
batch_size = args.batch_size
bc_coef = args.bc_coef
tau = args.tau
lr = args.lr

keys = hk.PRNGSequence(args.seed)
x = jnp.zeros((1, 2))
z = jnp.zeros((1, repr_dim))
agent = EmpowermentAgent(next(keys), x[0], 16)


optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate=lr))
opt_state = optimizer.init(agent)


num_tran = len(ds_obs)
m = defaultdict(list)
t = 0
times = []

# |%%--%%| <0kmuyUuRP8|WmUz0T11nQ>

# utility


@jax.jit
def step_fn(agent: EmpowermentAgent, opt_state, key, t):
    key, batch = agent.sample_batch(key)
    grad_fn = jax.value_and_grad(lambda agent, key, batch: agent.loss(key, batch), has_aux=True)
    (loss, metrics), grad = grad_fn(agent, key, batch)
    updates, opt_state = optimizer.update(grad, opt_state, agent)
    agent = optax.apply_updates(agent, updates)
    return loss, metrics, agent, opt_state, key


def plot_demo():
    A = all_data[repeats * 45]
    B = all_data[repeats * 85]
    tau = jnp.concatenate([A] + [B])
    lab = [False for x in A] + [True for x in B]
    idx = np.arange(len(tau))
    tau = np.array(list(reversed(tau)))
    lab = np.array(list(reversed(lab)))
    last = jnp.array([0, 20])
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.scatter(*tau.T, c=plt.cm.Blues(np.linspace(0, 1, len(tau))))
    plt.xlim([-30, 30])
    plt.ylim([-30, 30])
    plt.subplot(1, 2, 2)

    vals = jnp.array([dsd(x, last, params["cmd2_metric"]) for x in tau])
    plt.plot(idx[lab], [dsd(x, last, params["cmd2_metric"]) for x in tau[lab]], label="cmd2")
    plt.plot(
        idx[~lab],
        [dsd(x, last, params["cmd2_metric"]) for x in tau[~lab]],
        label="cmd2",
    )

    plt.plot(idx[lab], [dsd(x, last, params["cmd1_metric"]) for x in tau[lab]], label="cmd1")
    plt.plot(
        idx[~lab],
        [dsd(x, last, params["cmd1_metric"]) for x in tau[~lab]],
        label="cmd1",
    )

    plt.plot(idx, [p_goal(x, last, params) - p_goal(x, x, params) for x in tau], label="crl")
    near_origin = jnp.linalg.norm(tau, axis=-1) < 1
    for i in idx[near_origin]:
        plt.plot([i, i], [-5, 10], c="brown", alpha=0.5, linestyle="--")
    # plt.ylim((0, vals.max() * 4.5))
    plt.savefig("demo.png", dpi=250)


class Atomic:
    def __enter__(self):
        self.signal_received = False
        self.old_handler = signal.signal(signal.SIGINT, self.handler)

    def handler(self, sig, frame):
        self.signal_received = (sig, frame)
        logging.debug("SIGINT received. Delaying KeyboardInterrupt.")

    def __exit__(self, type, value, traceback):
        signal.signal(signal.SIGINT, self.old_handler)
        if self.signal_received:
            self.old_handler(*self.signal_received)


def plot_training(times, metrics):
    plt.figure(figsize=(7, 4))
    c_vec = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    mcount = len(metrics)
    plt.tight_layout()
    for index, k in enumerate(metrics.keys()):
        cols = 4
        plt.subplot((1 + len(metrics)) // cols, cols, index + 1)
        v = jnp.nan_to_num(np.array(metrics[k]))
        if len(v.shape) == 2:
            for col in v.T:
                plt.plot(col)
            plt.title("%s: %.2f" % (k, v[-1, 0]))
        else:
            assert len(v.shape) == 1
            plt.plot(times, v, alpha=0.1, c=c_vec[0])
            m_smooth = gaussian_filter1d(v, 1)
            plt.plot(times, m_smooth, c=c_vec[0])
            # window = m_smooth[max(-t // 2 - 200, -t) // 10 :]
            # mi, ma = np.min(window), np.max(window)
            # d = 0.3 * (ma - mi) + 0.01
            # plt.ylim([mi - d, ma + d])
            plt.title("%s: %.2f" % (k, np.mean(v[-5:])))


def plot_heat(env, agent: EmpowermentAgent):
    key = jax.random.key(0)
    env.reset(key)
    for traj in trajs[:20]:
        env.render(traj)
    x = np.linspace(*env.limits[0], 100)
    y = np.linspace(*env.limits[1], 100)
    X, Y = np.meshgrid(x, y)
    s = jnp.stack([X.ravel(), Y.ravel()], axis=-1)
    a0 = jnp.zeros((agent.z_dim, 2))
    values = jax.vmap(lambda s: agent.emp(agent.phi, key, s, a0))(s)
    values = values.reshape(X.shape)
    grid = plt.imshow(
        values,
        extent=[min(x), max(x), min(y), max(y)],
        origin="lower",
        interpolation="bilinear",
        vmin=np.min(values),
        vmax=np.max(values),
    )
    plt.xlim(env.limits[0])
    plt.ylim(env.limits[1])
    plt.gca().set_aspect("equal", adjustable="box")
    plt.axis("off")
    plt.colorbar(grid, fraction=0.046, pad=0.04)
    plt.tight_layout()


#|%%--%%| <WmUz0T11nQ|kJGuuvOVpW>



#|%%--%%| <kJGuuvOVpW|0S8LSzRULi>



# |%%--%%| <0S8LSzRULi|NcCIJvSM88>

### run training

plt.ioff()

plt.style.use("default")
sns.set_style("whitegrid")
key = next(keys)


@jax.jit
def scan_fn(carry, _):
    params, opt_state, key, t = carry
    loss, metrics, params, opt_state, key = step_fn(params, opt_state, key, t)
    t += 1
    return (params, opt_state, key, t), (loss, metrics)


for itr in tqdm.trange(int(500)):
    loss, metrics, agent, opt_state, key = step_fn(agent, opt_state, key, t)
    carry, xs = jax.lax.scan(
        scan_fn,
        (agent, opt_state, key, t),
        None,
        length=100,
    )
    with Atomic():
        agent, opt_state, key, t = carry
        loss, metrics = jax.tree.map(jnp.mean, xs)

        for k, v in metrics.items():
            m[k].append(v)
        times.append(t)

        if itr % 5 == 0 or itr < 10:
            plt.clf()
            plot_heat(env, agent)
            plot_training(times, m)
            plt.show()

#|%%--%%| <NcCIJvSM88|OMtRwFKLbs>

plot_heat(env, agent)
plt.show()

# |%%--%%| <OMtRwFKLbs|GLPfuwO9Jg>

# plotting code


def waypoint_mass(s, g, w, d):
    w, g = jnp.broadcast_arrays(w, g[None])
    weight = d(w, g)
    return weight


def plot_plan(key, s, g, d, policy, legend=False, ax=None):
    if ax is None:
        ax = plt.gca()
    s = jnp.array(s)
    g = jnp.array(g)
    ax.tick_params(labelbottom=False, labelleft=False, color="white")

    masses = waypoint_mass(s, g, ds_sampled, d) / repr_dim

    returns, _, pt = rollout_policy(params[policy], key, s, g, args.eval_steps)
    sk = 10
    for xy, xy_ in list(zip(pt[:-sk], pt[sk:]))[::sk]:
        dxy = xy_ - xy
        offset = 0.1 * dxy
        ax.arrow(
            *(xy + offset),
            *(dxy - offset),
            head_width=1,
            head_length=1,
            fc="k",
            ec="k",
            zorder=50,
            alpha=1.0,
            linewidth=2,
        )
        if jnp.linalg.norm(xy_ - g) < 2:
            break

    trunc = 5000
    ax.scatter(ds_sampled[:trunc, 0], ds_sampled[:trunc, 1], s=3.0, c=masses[:trunc], cmap="viridis_r")
    ssz = 10**2
    gsz = 16**2
    lw = 1.5
    ax.scatter(
        *s[None].T,
        marker="o",
        edgecolors="black",
        c="red",
        s=ssz,
        zorder=100,
        linewidth=lw,
    )
    ax.scatter(
        *g[None].T,
        marker="*",
        edgecolors="black",
        c="green" if returns > 0.5 else "orange",
        s=gsz,
        zorder=100,
        linewidth=lw,
    )
    if legend:
        ax.scatter(
            [],
            [],
            marker="o",
            edgecolors="black",
            c="red",
            s=ssz * 3,
            zorder=100,
            label="start",
            linewidth=lw,
        )
        ax.scatter(
            [],
            [],
            marker="*",
            edgecolors="black",
            c="green",
            s=gsz * 3,
            zorder=100,
            label="goal",
            linewidth=lw,
        )
    ax.set_aspect("equal")

    return returns > 0.5


def hillclimb(key, s, g, d):
    s = jnp.array(s)
    g = jnp.array(g)
    path = [s]
    key, subkey = jax.random.split(key)
    prop = jax.random.permutation(subkey, ds_obs)[:1500]
    prop = jnp.concatenate([prop, jnp.stack(path)])
    while jnp.linalg.norm(path[-1] - g) > 2 and len(path) < 50:
        key, subkey, subkey_ = jax.random.split(key, 3)
        proposals = prop[jnp.linalg.norm(prop - path[-1], axis=-1) < 2.5]
        # proposals = prop[jnp.any(jnp.linalg.norm(prop[None] - proposals[:, None], axis=-1) < 2, axis=0)]
        proposals = proposals + 0.2 * jax.random.normal(subkey, shape=proposals.shape)
        m_vec = path[-1] - (path[:1] + path)[-2]
        m_penalty = jnp.linalg.norm(m_vec) * 1e-2 * jnp.linalg.norm(proposals - (s + m_vec), axis=-1) ** 2
        still_penalty = -jnp.linalg.norm(proposals - path[-1], axis=-1) * 1e-3
        scores = jax.vmap(d, in_axes=(0, None))(proposals, g) + m_penalty + still_penalty
        s = proposals[jnp.argmin(scores)]
        path.append(s)
        past = jnp.stack(path[-5:])
        pdist = jnp.linalg.norm(past[:, None] - past[None], axis=-1)
        # if len(path) > 5 and jnp.all(pdist < 2):
        #    path = path[:-4]
        #    break
    return jnp.stack(path)


# |%%--%%| <GLPfuwO9Jg|gGQ4RB3kmx>

key = jax.random.PRNGKey(80)

# |%%--%%| <gGQ4RB3kmx|SgEIgKqzrN>

