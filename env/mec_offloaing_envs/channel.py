"""Link rates at a fixed 100 m. Table I and eq. (12) of arXiv:2205.06637.

Distance is not drawn per task. Both links use the same distance.
Only the MEC link takes interferers. V2V stays on the empty-channel rate.
The scheduler still turns Mbps into bytes/s with 1024**2/8.
"""

import math

L_METERS = 100.0
THETA = 4.0
NOISE_W = 1e-10
P_V2I_W = 0.4
P_V2V_W = 0.1
B_HZ = 10e6


def channel_gain(distance_m=L_METERS):
    return distance_m ** (-THETA)


# Other vehicles on the V2I channel. One lane, 100 m spacing, 300 m cell.
INTERFERER_MEAN = 3.0


def sinr(p_watt, n_other=0, distance_m=L_METERS):
    """SINR when every transmitter sits at the same distance.

    n_other is the count of equal-power interferers on this link.
    SINR(N) = SINR0 / (1 + N * SINR0) when the noise term is written out.
    """
    signal = p_watt * channel_gain(distance_m)
    return signal / (NOISE_W + n_other * signal)


def rate_bps(p_watt, n_other=0, distance_m=L_METERS):
    return B_HZ * math.log2(1.0 + sinr(p_watt, n_other, distance_m))


def rate_mbps(p_watt, n_other=0, distance_m=L_METERS):
    return rate_bps(p_watt, n_other, distance_m) / 1e6


# Empty channel. SINR_MEC = 40, SINR_V2V = 10.
IDLE_MEC_MBPS = rate_mbps(P_V2I_W, 0)
IDLE_V2V_MBPS = rate_mbps(P_V2V_W, 0)


def mec_mbps(n_other):
    """MEC rate with n_other other V2I transmitters. V2V does not use this."""
    return rate_mbps(P_V2I_W, int(n_other))


def draw_n_other(rng, mean=INTERFERER_MEAN):
    """One draw per graph. Every neighbor is assumed to transmit on V2I."""
    return int(rng.poisson(mean))


def airtime_s(nbytes, mbps):
    """Same byte-rate the scheduler uses: Mbps * 1024**2 / 8."""
    return nbytes / (mbps * (1024.0 * 1024.0 / 8.0))
