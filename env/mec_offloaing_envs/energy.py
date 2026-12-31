"""Battery and radio energy. Equations (4), (9), and (14) of arXiv:2205.06637.

The scheduler's byte clock is only for latency. CPU joules use cycles,
and radio joules use airtime. Waiting in a queue is not transmit time.
The MEC server processor is not in the sum. mu is fixed at 1.
"""

from env.mec_offloaing_envs.channel import P_V2I_W, P_V2V_W

K = 1e-28
F_UE_HZ = 1e9
CYCLES_PER_BIT = 3055.0
MU = 1.0


def cycles(nbytes):
    return CYCLES_PER_BIT * (float(nbytes) * 8.0)


def local_joules(nbytes):
    """k * C * f^2 on the input bits. C = 3055 * D_bits."""
    return MU * K * cycles(nbytes) * (F_UE_HZ ** 2)


def mec_joules(t_ul_s, t_dl_s):
    """Transmit power of the V2I link on both air times. No server CPU."""
    return P_V2I_W * (float(t_ul_s) + float(t_dl_s))


def v2v_joules(nbytes, t_ul_s, t_dl_s):
    """Helper CPU equals the local CPU, plus V2V transmit power on both air times."""
    radio = P_V2V_W * (float(t_ul_s) + float(t_dl_s))
    return radio + local_joules(nbytes)
