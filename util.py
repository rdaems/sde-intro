import jax
import jax.numpy as jnp
import diffrax
import random
from functools import partial


def get_random_key(seed=None):
    if seed is None:
        seed = random.randint(0, 2**31 - 1)
    return jax.random.PRNGKey(seed)


@partial(jax.jit, static_argnames=['dt'])
def sample_ou(key, theta, mu, sigma, x0, dt):
    ts = jnp.arange(0, 1 + dt, dt)
    drift = lambda t, x, args: theta * (mu - x)
    diffusion = lambda t, x, args: sigma
    brownian_motion = diffrax.VirtualBrownianTree(0., 1., tol=dt, shape=(), key=key)
    terms = diffrax.MultiTerm(diffrax.ODETerm(drift), diffrax.ControlTerm(diffusion, brownian_motion))
    solution = diffrax.diffeqsolve(terms, diffrax.EulerHeun(), 0., 1., dt0=dt, y0=x0, saveat=diffrax.SaveAt(ts=ts))
    return solution.ys


@partial(jax.jit, static_argnames=['dt'])
def kfe_ou(theta, mu, sigma, x0, dt, xs):
    """
    Solve the KFE for the OU process. The solution is Gaussian with mean m_t and variance v_t.
    Returns a heatmap of shape [num_x_points, num_time_points].
    """
    ts = jnp.arange(0, 1 + dt, dt)

    # ODEs for mean and variance
    def ode_rhs(t, y, args):
        m, v = y
        dm_dt = theta * (mu - m)
        dv_dt = -2 * theta * v + sigma ** 2
        return (dm_dt, dv_dt)

    # Solve ODEs
    term = diffrax.ODETerm(ode_rhs)
    solver = diffrax.Tsit5()
    solution = diffrax.diffeqsolve(term, solver, 0., 1., dt0=dt, y0=(x0, 1e-2), saveat=diffrax.SaveAt(ts=ts))
    ms, vs = solution.ys
    return jax.vmap(jax.scipy.stats.norm.pdf, (None, 0, 0))(xs, ms, jnp.sqrt(vs)).T
