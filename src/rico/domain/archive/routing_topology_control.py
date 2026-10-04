"""Directed, typed degree-preserving null for optional transmissions only."""
import hashlib
import numpy as np
import torch
from rico.domain.archive.selective_process_routing import compile_features, OPTIONAL_RELATIONS


def _present(values,sorted_reference):
    if not len(sorted_reference):return torch.zeros_like(values,dtype=torch.bool)
    at=torch.searchsorted(sorted_reference,values)
    return (at<len(sorted_reference))&(sorted_reference[at.clamp_max(len(sorted_reference)-1)]==values)


@torch.no_grad()
def rewire(graph,device='cuda',seed=904733,rounds=64):
    """Disjoint source swaps, stratified by relation, sign and endpoint kinds.

    Destinations and their raw weights stay in their original slots. Reject
    new self-loops, existing pairs and simultaneous duplicate proposals.
    The result is a constrained null realization, not a uniform graph sample.
    """
    feature,kinds,source,target,role,raw,optional=compile_features(graph)
    n=len(kinds);selected=np.flatnonzero(optional)
    s=torch.as_tensor(source[selected],device=device).clone();original=s.clone()
    t=torch.as_tensor(target[selected],device=device);r=torch.as_tensor(role[selected],device=device)
    k=torch.as_tensor(kinds,device=device);w=torch.as_tensor(raw[selected],device=device)
    strata=((r*5+k[s])*5+k[t])*3+(w.sign().long()+1)
    generator=torch.Generator(device=device).manual_seed(seed);accepted=0
    def codes(x):return (r*n+x)*n+t
    # Existing multiedges, if any, remain protected; no new pair is introduced twice.
    for _ in range(rounds):
        random=torch.randperm(len(s),device=device,generator=generator)
        order=random[torch.argsort(strata[random],stable=True)]
        a=order[0:len(order)//2*2:2];b=order[1:len(order)//2*2:2]
        valid=(strata[a]==strata[b])&(s[a]!=s[b])&(t[a]!=t[b])&(s[b]!=t[a])&(s[a]!=t[b])
        ca=(r[a]*n+s[b])*n+t[a];cb=(r[b]*n+s[a])*n+t[b]
        current=torch.sort(codes(s)).values
        valid&=~_present(ca,current)&~_present(cb,current)
        proposals=torch.cat((ca,cb));_,inverse,count=torch.unique(proposals,return_inverse=True,return_counts=True)
        unique=count[inverse]==1;valid&=unique[:len(a)]&unique[len(a):]
        a=a[valid];b=b[valid];sa=s[a].clone();s[a]=s[b];s[b]=sa;accepted+=len(a)
    assert torch.equal(torch.sort(strata*n+original).values,torch.sort(strata*n+s).values)
    assert torch.equal(k[s],k[original])
    old_codes=codes(original);new_codes=codes(s)
    assert torch.unique(new_codes).numel()>=torch.unique(old_codes).numel()
    assert not ((s==t)&(original!=t)).any()
    result={key:value.copy() if isinstance(value,np.ndarray) else value for key,value in graph.items()}
    cursor=0;rows=[]
    for i,name in enumerate(map(str,graph['relation_names'])):
        if name=='complex_required_component':continue
        count=len(graph[f'edge_{i}_weight'])
        if name in OPTIONAL_RELATIONS:
            positions=np.flatnonzero(role[selected]==i);changed=s[torch.as_tensor(positions,device=device)].cpu().numpy()
            result[f'edge_{i}_index'][0]=changed
            before=graph[f'edge_{i}_index'];after=result[f'edge_{i}_index']
            assert np.array_equal(np.bincount(before[0],minlength=n),np.bincount(after[0],minlength=n))
            assert np.array_equal(before[1],after[1])
            oldset=torch.sort(old_codes[r==i]).values
            rows.append(dict(relation=name,edges=count,moved_slots=int((s[r==i]!=original[r==i]).sum()),
                novel_pairs=int((~_present(new_codes[r==i],oldset)).sum())))
        cursor+=count
    np.testing.assert_array_equal(compile_features(result)[0],feature)
    for key,value in graph.items():
        if key.startswith('edge_') and key.endswith('_index'):
            i=int(key.split('_')[1])
            if str(graph['relation_names'][i]) in OPTIONAL_RELATIONS:continue
        np.testing.assert_array_equal(result[key],value)
    digest=hashlib.sha256(s.cpu().numpy().tobytes()).hexdigest()
    return result,dict(seed=seed,rounds=rounds,accepted_swaps=accepted,optional_edges=len(s),
        moved_slots=int((s!=original).sum()),novel_pairs=int((~_present(new_codes,torch.sort(old_codes).values)).sum()),
        source_sha256=digest,relations=rows,degree_and_type_features_identical=True,
        destination_weight_slots_identical=True,retained_arrays_identical=True)
