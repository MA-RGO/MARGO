"""IBM Graph2Seq encoder, wired to the untouched MRLCO decoder.

The graph stack is `optimized_gcn_encode` from
https://github.com/IBM/Graph2Seq (`main/model.py`): bidirectional
MeanAggregator, 4 layers, 4 resampled neighbors, concat, then ReLU.

That stack emits node vectors of width 4 * hidden and one max-pooled
state whose cell and hidden are the same vector. The MRLCO decoder is a
2-layer LSTM of width 128 with Luong attention, and it is not modified.
The only adaptation is the tensor that crosses that boundary: node
memory is projected to 128 and passed through tanh, and the pooled
vector is projected to one 128-d state per decoder layer, still with
c == h inside each layer, matching Graph2Seq's LSTMStateTuple.
"""

import tensorflow as tf
from tensorflow.contrib.rnn import LSTMStateTuple

from policies.graph2seq_modules.aggregators import MeanAggregator
from policies.graph2seq_modules.neigh_samplers import UniformNeighborSampler

# Graph2Seq configure.py defaults, except hidden width.
# Their hidden is 100 because their word embedding is 100. Here the
# MRLCO embedding that already feeds the encoder is 128, and Graph2Seq
# sets the embedding width equal to hidden_layer_dim.
SAMPLE_LAYER_SIZE = 4
SAMPLE_SIZE_PER_LAYER = 4
CONCAT = True
DIRECTION = "bi"
ADJ_DIM = 20


def _resampled_neighbors(adj, sample):
    """Neighbor ids padded by cycling real neighbors, as Graph2Seq assumes.

    `adj` is [batch, nodes, nodes]. A 1 at [b, i, j] is an edge i -> j
    in the same order as the observation rows. Isolated nodes use self.
    """
    nodes = tf.shape(adj)[1]
    batch = tf.shape(adj)[0]
    values, order = tf.nn.top_k(adj, k=ADJ_DIM)
    degree = tf.reduce_sum(tf.cast(values > 0.5, tf.int32), axis=-1)
    deg_safe = tf.maximum(degree, 1)
    slots = tf.range(sample)
    which = tf.mod(slots[None, None, :], deg_safe[:, :, None])
    one = tf.constant(1, dtype=tf.int32)
    sample_t = tf.constant(sample, dtype=tf.int32)
    batch_idx = tf.tile(tf.range(batch)[:, None, None], tf.stack([one, nodes, sample_t]))
    node_idx = tf.tile(tf.range(nodes)[None, :, None], tf.stack([batch, one, sample_t]))
    gathered = tf.gather_nd(order, tf.stack([batch_idx, node_idx, which], axis=-1))
    self_idx = tf.tile(tf.range(nodes)[None, :, None], tf.stack([batch, one, sample_t]))
    use_self = tf.tile(tf.equal(degree, 0)[:, :, None], [1, 1, sample])
    local = tf.where(use_self, self_idx, gathered)
    offset = tf.range(batch)[:, None, None] * nodes
    return tf.reshape(local + offset, [-1, sample])


def create_graph2seq_encoder(encoder_inputs, raw_inputs, hidden_dim, num_decoder_layers):
    """Return decoder memory [batch, nodes, hidden] and a 2-layer LSTM state."""
    nodes = ADJ_DIM
    adj = raw_inputs[:, :, -nodes:]
    adj = adj * (1.0 - tf.eye(nodes))
    fw_adj = _resampled_neighbors(adj, SAMPLE_SIZE_PER_LAYER)
    bw_adj = _resampled_neighbors(tf.transpose(adj, [0, 2, 1]), SAMPLE_SIZE_PER_LAYER)

    batch = tf.shape(encoder_inputs)[0]
    flat_nodes = batch * nodes
    embedded = tf.reshape(encoder_inputs, [flat_nodes, hidden_dim])
    node_ids = tf.range(flat_nodes)

    fw_hidden = embedded
    bw_hidden = embedded
    fw_neighbors = UniformNeighborSampler(fw_adj)((node_ids, SAMPLE_SIZE_PER_LAYER))
    bw_neighbors = UniformNeighborSampler(bw_adj)((node_ids, SAMPLE_SIZE_PER_LAYER))
    neighbor_len = tf.ones([flat_nodes], dtype=tf.float32) * float(SAMPLE_SIZE_PER_LAYER)

    for layer in range(SAMPLE_LAYER_SIZE):
        dim_mul = 1 if layer == 0 else 2
        fw_aggregator = MeanAggregator(
            dim_mul * hidden_dim, hidden_dim, concat=CONCAT, mode="train")
        if layer == 0:
            fw_neigh_h = tf.nn.embedding_lookup(embedded, fw_neighbors)
        else:
            padded = tf.concat([fw_hidden, tf.zeros([1, dim_mul * hidden_dim])], 0)
            fw_neigh_h = tf.nn.embedding_lookup(padded, fw_neighbors)
        fw_hidden = fw_aggregator((fw_hidden, fw_neigh_h, neighbor_len))

        if DIRECTION == "bi":
            bw_aggregator = MeanAggregator(
                dim_mul * hidden_dim, hidden_dim, concat=CONCAT, mode="train")
            if layer == 0:
                bw_neigh_h = tf.nn.embedding_lookup(embedded, bw_neighbors)
            else:
                padded = tf.concat([bw_hidden, tf.zeros([1, dim_mul * hidden_dim])], 0)
                bw_neigh_h = tf.nn.embedding_lookup(padded, bw_neighbors)
            bw_hidden = bw_aggregator((bw_hidden, bw_neigh_h, neighbor_len))

    width = 2 * hidden_dim
    fw_hidden = tf.reshape(fw_hidden, [-1, nodes, width])
    if DIRECTION == "bi":
        bw_hidden = tf.reshape(bw_hidden, [-1, nodes, width])
        hidden = tf.concat([fw_hidden, bw_hidden], axis=2)
    else:
        hidden = fw_hidden

    hidden = tf.nn.relu(hidden)
    memory = tf.tanh(tf.layers.dense(hidden, hidden_dim, activation=None, name="decoder_memory"))

    pooled = tf.reduce_max(hidden, axis=1)
    states = []
    for layer_id in range(num_decoder_layers):
        projected = tf.layers.dense(
            pooled, hidden_dim, activation=tf.tanh, name="decoder_state_%d" % layer_id)
        states.append(LSTMStateTuple(c=projected, h=projected))
    encoder_state = states[0] if num_decoder_layers == 1 else tuple(states)
    return memory, encoder_state
