from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent

def test_no_generated_values_in_demo_pages():
    for name in ['4_Transaction_Explorer.py','5_Explanation_Comparison.py','6_Reliability_Analytics.py']:
        text=(ROOT/'dashboard'/'pages'/name).read_text(encoding='utf-8')
        assert 'np.random' not in text
        assert 'random.' not in text

def test_verified_prediction_files_exist():
    for cond in ['C0','C1']:
        assert (ROOT/'outputs'/'metrics'/f'graphsage_{cond}_seed42_predictions.csv').exists()

def test_pending_pages_do_not_claim_results():
    p5=(ROOT/'dashboard'/'pages'/'5_Explanation_Comparison.py').read_text(encoding='utf-8')
    p6=(ROOT/'dashboard'/'pages'/'6_Reliability_Analytics.py').read_text(encoding='utf-8')
    assert 'not yet complete' in p5
    assert 'No genuine reliability result table exists yet' in p6


def test_transaction_lab_has_no_generated_fallback():
    text=(ROOT/'dashboard'/'pages'/'7_Transaction_Investigation_Lab.py').read_text(encoding='utf-8')
    implementation=(ROOT/'src'/'transaction_investigation.py').read_text(encoding='utf-8')
    for forbidden in ['np.random', 'random.']:
        assert forbidden not in text
        assert forbidden not in implementation
    assert 'elliptic_temporal_graphs.pt' in implementation
    assert 'model_state_dict' in implementation
    assert 'Ground truth is unavailable' in text or 'ground truth is unavailable' in text
