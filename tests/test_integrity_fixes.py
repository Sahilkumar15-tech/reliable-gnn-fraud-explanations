"""Data-independent regression tests; synthetic inputs are not research results."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch_geometric.data import Data
from sklearn.metrics import f1_score, matthews_corrcoef
from src.evaluate import compute_metrics, optimize_threshold, run_statistical_tests, holm_adjust
from src.models import GraphSAGEClassifier, FocalLoss
from src.explain import run_gnnexplainer
from src.transaction_investigation import classify_transaction_input, explanation_input_fingerprint, explain_transaction

@pytest.mark.parametrize('y,p,expected', [([0,0,0],[.1,.2,.3],(3,0,0,0)),([1,1],[.8,.9],(0,0,0,2)),([0,1],[.8,.2],(0,1,1,0))])
def test_confusion_counts(y,p,expected):
    m=compute_metrics(y,p)
    assert tuple(m[k] for k in ('tn','fp','fn','tp')) == expected
    assert sum(m[k] for k in ('tn','fp','fn','tp')) == len(y)

@pytest.mark.parametrize('labels,probs', [([],[]),([0],[np.nan]),([0],[1.1]),([2],[.1]),([0,1],[.2]),([[0]],[[.2]])])
def test_reject_invalid_metric_inputs(labels,probs):
    with pytest.raises(ValueError): compute_metrics(labels,probs)

def test_undefined_auc_not_chance():
    m=compute_metrics([0,0],[.2,.3])
    assert np.isnan(m['roc_auc']) and np.isnan(m['pr_auc'])

@pytest.mark.parametrize('metric',['f1','mcc'])
def test_exact_threshold_matches_brute_force(metric):
    rng=np.random.default_rng(19)
    for _ in range(10):
        p=np.round(rng.random(30),2); y=rng.integers(0,2,30)
        th,score=optimize_threshold(y,p,metric)
        fn=f1_score if metric=='f1' else matthews_corrcoef
        candidates=np.r_[np.unique(p),np.nextafter(p.max(),np.inf)]
        assert score == pytest.approx(max(fn(y,p>=v) for v in candidates))
        assert fn(y,p>=th) == pytest.approx(score)

def test_threshold_outside_historical_grid():
    th,score=optimize_threshold([0,0,1,1],[.001,.002,.01,.02])
    assert th < .05 and score == 1
    _,old=optimize_threshold([0,0,1,1],[.001,.002,.01,.02],search='legacy_grid')
    assert old == 0

@pytest.mark.parametrize('bad', ['bad', 'precision'])
def test_unknown_threshold_metric_rejected(bad):
    with pytest.raises(ValueError): optimize_threshold([0,1],[.1,.9],metric=bad)

@pytest.mark.parametrize('arrays', [([1,2,3],[1,2],[1,2,3]),([1,2,3],[1,np.nan,3],[1,2,3]),([],[],[])])
def test_unpaired_statistics_rejected(arrays):
    with pytest.raises(ValueError): run_statistical_tests(*arrays)

def test_holm_known_answer():
    assert holm_adjust([.01,.04,.03]).tolist() == pytest.approx([.03,.06,.06])

def test_identical_statistic_inputs():
    r=run_statistical_tests([1,2,3],[1,2,3],[1,2,3])
    assert r['friedman']['p_value']==1
    assert all(v['p_holm']==1 and v['n_effective']==0 for v in r['pairwise'].values())

@pytest.mark.parametrize('text',['²','-5','1e9','', '9'*100])
def test_numeric_input_is_safe(text):
    assert classify_transaction_input(text)['can_run_inference'] is False

def test_whitespace_numeric_input():
    bundle=SimpleNamespace(tx_lookup={199945135:(0,0)})
    assert classify_transaction_input(' 199945135 ',bundle)['tx_id']==199945135

@pytest.fixture
def tiny_bundle():
    torch.manual_seed(5)
    graph=Data(x=torch.randn(3,4),edge_index=torch.tensor([[1],[2]]),y=torch.tensor([0,1,-1]),tx_id=torch.tensor([101,102,103]),timestep=36)
    model=GraphSAGEClassifier(4,5,1,0).eval()
    return SimpleNamespace(tx_lookup={101:(0,0)},temporal_graphs=[graph],models={'C0':model},thresholds={'C0':.5},checkpoints={'C0':{'seed':42}},device=torch.device('cpu'))

def test_fingerprint_tracks_inputs(tiny_bundle):
    b=tiny_bundle; f=lambda: explanation_input_fingerprint(b,101,'C0')
    orig=f(); assert orig==f()
    with torch.no_grad(): next(b.models['C0'].parameters()).add_(.01)
    assert f()!=orig
    before=f(); b.temporal_graphs[0].x[0,0]+=1; assert f()!=before
    before=f(); b.thresholds['C0']=.7; assert f()!=before

def test_cache_requires_runtime_data():
    with pytest.raises(AttributeError):
        explain_transaction(SimpleNamespace(checkpoints={'C0':{'seed':42}}),199945135,'C0')

def test_isolated_node_edge_schema(tiny_bundle):
    b=tiny_bundle
    r=run_gnnexplainer(b.models['C0'],b.temporal_graphs[0],0,42,42,epochs=2)
    assert len(r['feature_mask'])==4
    assert r['edge_mask']==[]
    assert r['edge_identifiers']['source_tx_id']==[]

@pytest.mark.parametrize('alpha',[.25,.75])
def test_focal_formula_and_gradients(alpha):
    logits=torch.tensor([-2.,0.,2.],requires_grad=True); y=torch.tensor([0.,1.,1.])
    result=FocalLoss(alpha,2,reduction='none')(logits,y)
    prob=logits.sigmoid(); pt=torch.where(y==1,prob,1-prob); at=torch.where(y==1,alpha,1-alpha)
    assert torch.allclose(result,-at*(1-pt)**2*torch.log(pt),atol=1e-6)
    result.sum().backward(); assert torch.isfinite(logits.grad).all()

def test_focal_gamma_zero_weighted_bce():
    x=torch.tensor([-20.,0.,20.],requires_grad=True); y=torch.tensor([0.,1.,1.])
    expected=torch.nn.functional.binary_cross_entropy_with_logits(x,y,reduction='none')*.5
    assert torch.allclose(FocalLoss(.5,0,'none')(x,y),expected)

def test_bootstrap_constant_and_seeded():
    from scripts.analyse_study_v3 import bootstrap_mean
    assert bootstrap_mean([2,2,2])==(2,2)
    assert bootstrap_mean([1,2,3],repetitions=1000)==bootstrap_mean([1,2,3],repetitions=1000)

def test_no_fabricated_zero_vector_stability():
    from src.explain import compute_stability,compute_seed_reproducibility
    assert np.isnan(compute_stability(np.zeros(3),np.zeros(3)))
    assert np.isnan(compute_seed_reproducibility(np.zeros(3),np.zeros(3)))

def test_live_fidelity_and_cache_invalidation(tiny_bundle,tmp_path,monkeypatch):
    import src.transaction_investigation as ti
    monkeypatch.setattr(ti,'EXPLANATIONS_DIR',tmp_path)
    b=tiny_bundle
    b.temporal_graphs[0].edge_index=torch.tensor([[1,2],[0,1]])
    a=ti.explain_transaction(b,101,'C0',epochs=2,save_artifact=True)
    assert np.isfinite(a['feature_fidelity']['removal_drop'])
    assert a['feature_fidelity']['baseline'].startswith('zero')
    cached=ti.explain_transaction(b,101,'C0',epochs=2)
    assert cached['input_fingerprint']==a['input_fingerprint']
    assert cached['runtime_seconds']==a['runtime_seconds']
    b.thresholds['C0']=.7
    fresh=ti.explain_transaction(b,101,'C0',epochs=2)
    assert fresh['input_fingerprint']!=a['input_fingerprint']
    assert len(list((tmp_path/'live/_history').glob('*.json')))==1

def test_cohort_is_seeded_and_prediction_independent():
    from scripts.run_cohort_v3 import select_cohort
    graphs=[Data(x=torch.zeros(4,2),y=torch.tensor([0,0,1,-1]),tx_id=torch.arange(4)+100*t,timestep=t) for t in [34,35,36]]
    a=select_cohort(graphs,4,42)
    assert a==select_cohort(graphs,4,42)
    assert len({r[2] for r in a})==4
    assert {r[3] for r in a}=={35,36} and {r[4] for r in a}=={0,1}
    with pytest.raises(ValueError):select_cohort(graphs,100,42)

@pytest.mark.parametrize('kwargs',[{'alpha':-1},{'alpha':np.nan},{'gamma':-1},{'reduction':'bad'}])
def test_invalid_focal_config_rejected(kwargs):
    with pytest.raises(ValueError):FocalLoss(**kwargs)

def test_checkpoint_does_not_mislabel_test_metrics(tmp_path):
    from src.train import save_checkpoint
    model=GraphSAGEClassifier(2,3,1,0)
    dest=tmp_path/'test.pt'
    save_checkpoint(model,dest,metrics={'f1':.2},validation_metrics={'f1':.8})
    saved=torch.load(dest,weights_only=False,map_location='cpu')
    assert saved['metrics']['f1']==.2 and saved['validation_metrics']['f1']==.8

def test_isolated_last_node_edge_schema(tiny_bundle):
    b=tiny_bundle;b.temporal_graphs[0].edge_index=torch.tensor([[0],[1]])
    r=run_gnnexplainer(b.models['C0'],b.temporal_graphs[0],2,42,42,epochs=2)
    assert r['edge_mask']==[] and r['edge_identifiers']['source_node_idx']==[]
