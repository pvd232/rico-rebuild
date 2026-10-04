import numpy as np
from rico.domain.archive.routing_topology_control import rewire
from test_mechanism_activity import toy


def graph():
    g=toy();n=24
    g['state_ids']=np.array([f'g{i}' for i in range(n)])
    g['state_ids'][12:]=[f'p{i}' for i in range(12)]
    g['process_group']=np.r_[np.full(12,-1),np.arange(12)]
    g['edge_1_index']=np.array([np.repeat(np.arange(12,24),2),np.ravel(np.column_stack((np.arange(12),np.roll(np.arange(12),1))))])
    g['edge_1_weight']=np.tile(np.array([.5,1.],np.float32),12)
    return g


def test_rewire_preserves_required_types_degrees_signs_and_input():
    g=graph();before={k:v.copy() for k,v in g.items()};out,receipt=rewire(g,device='cpu')
    assert receipt['moved_slots']>12 and receipt['novel_pairs']>12
    old=g['edge_1_index'];new=out['edge_1_index']
    for axis in (0,1):np.testing.assert_array_equal(np.bincount(old[axis],minlength=24),np.bincount(new[axis],minlength=24))
    assert len(set(map(tuple,new.T)))==new.shape[1]
    assert (new[0]!=new[1]).all() and (new[0]>=12).all() and (new[1]<12).all()
    np.testing.assert_array_equal(out['edge_1_weight'],g['edge_1_weight'])
    np.testing.assert_array_equal(out['edge_0_index'],g['edge_0_index'])
    for k,v in g.items():np.testing.assert_array_equal(v,before[k])
    other,rr=rewire(g,device='cpu');np.testing.assert_array_equal(other['edge_1_index'],new)
    assert rr==receipt


def test_unmovable_edges_stay_valid():
    g=toy();out,receipt=rewire(g,device='cpu')
    assert receipt['moved_slots']==0
    np.testing.assert_array_equal(out['edge_1_index'],g['edge_1_index'])
