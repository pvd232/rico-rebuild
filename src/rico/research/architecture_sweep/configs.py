"""Predeclared complete finite sweep; each candidate is ONE checkpoint/predictor."""
from dataclasses import replace
from .model import Config
from .data import LEVELS, SEEDS


def configurations(level: str) -> list[Config]:
    result=[]
    for representation in ('linear','mlp','regulatory','heterogeneous'):
        for head in ('retrieval','empirical','signed'):
            for recipe in ('a','b'):
                result.append(Config(representation=representation,head=head,alphagenome=level,
                    learning_rate=.0003 if recipe=='a' else .001,
                    weight_decay=.001 if recipe=='a' else .01,dropout=.1 if recipe=='a' else .2,replicate=recipe))
    base=Config(representation='heterogeneous',alphagenome=level,replicate='extension')
    for selector in ('gumbel','rl','random'):
        for budget in (8,16):
            for head in ('empirical','signed'):
                result.append(replace(base,selector=selector,budget=budget,head=head))
    for sign in ('free','soft','shuffle'):
        result.append(replace(base,head='signed',sign_mode=sign))
    result.append(replace(base,head='signed',relation_mode='reverse'))
    for activity in ('head','intervention'):
        result.append(replace(base,head='signed',recurrent=True,activity_mode=activity))
    for head in ('retrieval','signed'):
        result.append(replace(base,head=head,edge_attention=True))
    for rep in ('mlp','heterogeneous'):
        result.append(replace(base,head='retrieval',representation=rep,family_skip=True))
    result.append(replace(base,head='signed',relation_mode='unsigned'))
    result.append(replace(base,head='signed',relation_mode='rewire'))
    assert len(result)==48 and len({c.name for c in result})==48
    assert all(c.head!='mixture' for c in result), 'No output ensembling'
    return result


def suite() -> list[Config]:
    values=[c for level in LEVELS for c in configurations(level)]
    # Objective-matched controls on canonical clean Family64, without a learned
    # biological representation. The immutable original is replayed separately.
    for recipe in ('a','b'):
        values.append(Config(representation='frozen_identity',head='retrieval',alphagenome='off',
            replicate=recipe,learning_rate=.0003 if recipe=='a' else .001,
            weight_decay=.001 if recipe=='a' else .01))
    assert len(values)==146
    return values


def specification() -> dict:
    return {'schema':'rico.clean.architecture-sweep.spec.v2','models':len(suite()),
        'fits':len(suite())*len(SEEDS),'seeds':list(SEEDS),'canonical_seed':123457,
        'configurations':[c.record() for c in suite()],
        'incumbent_hold_pd':0.5711695111111512,'incumbent_mean_hold_pd':0.5706092076082351,
        'incumbent_remains_frozen':True,'posthoc_ensembles':False,'output_mixture_heads':False,
        'core_fits':216,'extension_fits':216,'objective_matched_control_fits':6,
        'selection':'mean deployment-faithful TUNE over three fixed seeds; canonical seed unchanged',
        'RL':'without-replacement context actions; FIT response loss advantage against a greedy rollout; no HOLD reward',
        'RL_checkpoint_eligibility':'at least 100 policy-gradient updates after 100-update Gumbel warmup',
        'sparse_graph':'root plus 8 or 16 context nodes; induced-edge message passing after node selection',
        'relation_mixing':'learned within-network latent relation gates, not averaging separately trained predictions',
        'AlphaGenome':'original positional K562 RNA, TF, histone, ATAC; off/TF/four-modality capacity matched',
        'mechanisms':'signed masked named-TF readout; soft/free/shuffled-sign controls; recurrent and root-TF intervention drive',
        'coverage_caveat':'non-TF activity initiation remains learned and unconstrained; no invented PPI signs',
        'source_spec_extension':'The attached graph-identity specification supplies V1-V4 and shared-identity boundary; RL and mechanistic decoders are conversation-authorized extensions.',
        'HOLD':'reported for every completed fit only after its checkpoint and prediction freeze; repeatedly used developmental set',
        'promotion':'never automatic from a partial sweep; retain incumbent until complete result review',
        'reused_previous_model_results':False,'reused_verified_external_preprocessing':True}


def coupled_configurations(level: str) -> list[Config]:
    """Coverage-capable single-network regulatory factorization and matched controls."""
    base=Config(representation='heterogeneous',head='signed',alphagenome=level,
                free_programs=32,replicate='coupled_a')
    return [base,
        replace(base,replicate='coupled_b',learning_rate=.001,weight_decay=.01,dropout=.2),
        replace(base,representation='mlp'),
        replace(base,head='empirical',replicate='matched_capacity'),
        replace(base,sign_mode='free'),replace(base,sign_mode='shuffle'),
        replace(base,selector='gumbel',budget=16),replace(base,selector='rl',budget=16)]


def coupled_suite() -> list[Config]:
    result=[c for level in LEVELS for c in coupled_configurations(level)]
    assert len(result)==24 and len({c.name for c in result})==24
    return result
