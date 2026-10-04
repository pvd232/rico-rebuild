"""Evidence-shared process descriptors for supported and fallback processes."""
import numpy as np


def process_descriptors(graph, nodes):
    relations = list(graph['relation_names'])
    x = np.zeros((len(graph['state_ids']),7+2*len(relations)),np.float32)
    np.add.at(x,(graph['seed_node'],graph['seed_role']),np.abs(graph['seed_value']))
    for k in range(len(relations)):
        source,target = graph[f'edge_{k}_index']
        weights = np.abs(graph[f'edge_{k}_weight'])
        np.add.at(x[:,7+2*k],source,weights)
        np.add.at(x[:,8+2*k],target,weights)
    x = np.log1p(x[nodes])
    supported = graph['process_group'][nodes] >= 0
    if not supported.any():
        raise ValueError('Process descriptor scaling requires supported processes')
    scale = np.maximum(np.sqrt(np.mean(x[supported]**2,axis=0)),1.)
    return (x/scale).astype(np.float32)
