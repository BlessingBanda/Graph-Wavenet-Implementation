"""
generate_se.py  (new for STIGNF)
================================
Builds the spatial embedding (SE) that STIGNF's STE generator needs: one
64-dimensional vector per sensor, learned with node2vec on the distance graph
(Section IV.A.1 of the STIGNF paper).

How node2vec works, in two steps:
  1. Random walks. Start a walk at every sensor, many times, and keep hopping
     along graph edges. Heavier edges (closer sensors) are more likely. Two
     knobs bias each hop: p (how likely the walk steps straight back) and
     q (whether it stays near where it came from or moves outward).
  2. Skip-gram (word2vec). Treat each walk as a "sentence" of sensor IDs and
     learn vectors so that sensors that appear near each other in walks get
     similar vectors.

Defaults follow GMAN's generateSE.py, the script STIGNF's STE is modelled on:
directed graph, p = 2, q = 1, 100 walks per node, walk length 80,
window 10, 64 dimensions, 1000 training epochs.

Usage
    python generate_se.py --adjdata data/sensor_graph/adj_mx.pkl --output data/sensor_graph/SE_METR-LA.txt
    python generate_se.py --adjdata data/sensor_graph/adj_mx_bay.pkl --output data/sensor_graph/SE_PEMS-BAY.txt

Needs gensim (pip install gensim). Only this script needs it; training does not.

Output: word2vec text format, read by util.load_se(): the first line is "N D",
then "node_index v_1 ... v_D", where node_index is the row in adj_mx.pkl. The
same ordering as the data columns is guaranteed because the matrix comes from
the same adj_mx.pkl that train.py loads.
"""
import argparse
import time

import numpy as np

import util


def node2vec_walks(adj, num_walks, walk_length, p, q, seed):
    """Biased second-order random walks on a weighted, directed graph.

    adj[i, j] > 0 means an edge i -> j with weight adj[i, j].
    Transition from the current node v (having arrived from t) to a neighbour x:
        weight(v, x) / p   if x == t                  (step back)
        weight(v, x)       if there is an edge x -> t (stay close to t)
        weight(v, x) / q   otherwise                  (move outward)
    This is the rule in the original node2vec code (Grover and Leskovec, 2016).
    Note: GMAN's script writes every node pair to its edge list, including
    zero-weight pairs, which makes every node "adjacent" to every other one
    and silently disables q. Here only real (non-zero) edges count.
    """
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    nbrs = [np.nonzero(adj[i])[0] for i in range(n)]       # out-neighbours of each node
    wts = [adj[i, nbrs[i]].astype(np.float64) for i in range(n)]
    has_edge = adj > 0
    walks = []
    for _ in range(num_walks):
        for start in rng.permutation(n):
            walk = [int(start)]
            while len(walk) < walk_length:
                cur = walk[-1]
                if len(nbrs[cur]) == 0:
                    break
                w = wts[cur]
                if len(walk) > 1:
                    prev = walk[-2]
                    cand = nbrs[cur]
                    bias = np.where(cand == prev, 1.0 / p,
                                    np.where(has_edge[cand, prev], 1.0, 1.0 / q))
                    w = w * bias
                walk.append(int(rng.choice(nbrs[cur], p=w / w.sum())))
            walks.append([str(v) for v in walk])
    return walks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adjdata', type=str, required=True, help='adj_mx.pkl from DCRNN')
    parser.add_argument('--output', type=str, required=True, help='where to write the SE text file')
    parser.add_argument('--p', type=float, default=2.0)
    parser.add_argument('--q', type=float, default=1.0)
    parser.add_argument('--num_walks', type=int, default=100)
    parser.add_argument('--walk_length', type=int, default=80)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--window', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    from gensim.models import Word2Vec   # imported here so training never needs gensim

    _, _, adj = util.load_pickle(args.adjdata)
    adj = np.asarray(adj, dtype=np.float64)
    print('graph:', adj.shape[0], 'nodes,', int((adj > 0).sum()), 'non-zero entries (self-loops included)')

    t0 = time.time()
    walks = node2vec_walks(adj, args.num_walks, args.walk_length, args.p, args.q, args.seed)
    print('walks: {} walks in {:.1f}s'.format(len(walks), time.time() - t0))

    t0 = time.time()
    model = Word2Vec(sentences=walks, vector_size=args.dim, window=args.window, min_count=0, sg=1,
                     workers=args.workers, epochs=args.epochs, seed=args.seed)
    model.wv.save_word2vec_format(args.output)
    print('skip-gram: {} epochs in {:.1f}s, saved {}'.format(args.epochs, time.time() - t0, args.output))

    se = util.load_se(args.output, adj.shape[0])   # read it back to check every node is present
    print('check: SE shape', se.shape)


if __name__ == '__main__':
    main()
