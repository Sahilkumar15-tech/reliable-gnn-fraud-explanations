"""Page 3: Statistical Tests & Hypothesis Testing."""
import sys
from pathlib import Path
import streamlit as st
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import load_custom_css

st.set_page_config(page_title="Statistical Tests | Reliable GNN Fraud", page_icon="🧪", layout="wide")
load_custom_css()

st.title("🧪 Statistical Significance Testing (Wilcoxon Signed-Rank)")
st.markdown("Pairwise statistical significance testing across test timesteps (35–49) evaluating whether imbalance correction strategies (C1 Weighted BCE and C2 Focal Loss) meaningfully diverge from baseline BCE (C0).")

wilc_p = PROJECT_ROOT / "outputs/metrics/wilcoxon_test_results.csv"
if wilc_p.exists():
    df = pd.read_csv(wilc_p)
    st.subheader("Wilcoxon Signed-Rank Test Results")
    st.dataframe(df.style.format({"statistic": "{:.4f}", "p_value": "{:.4f}"}), use_container_width=True)
    
    st.markdown("""
    ### 💡 How to Read These Statistics:
    * **Why is `statistic = 0.0` for C0 vs C1 and C0 vs C2?**
      In the Wilcoxon Signed-Rank test, the statistic $W$ sums the ranks of differences with the less frequent sign. When one model consistently outperforms or diverges from another across test steps in one direction, the opposite sum of ranks is **0.0** — representing the **strongest possible divergence**, resulting in significant $p$-values ($p = 0.0077$ and $p = 0.0117 < 0.05$).
    * **Why is `statistic = 13.0` and `significant_p05` UNCHECKED for C1 vs C2?**
      Both C1 (Weighted BCE) and C2 (Focal Loss) are imbalance-correction methods. Across test timesteps, they trade minor wins and perform comparably, yielding a balanced rank sum ($W = 13.0$) and $p = 0.2604$. Because $p > 0.05$, the difference is **not statistically significant** — confirming both methods achieve similar imbalance correction!
    """)
    st.caption("Temporal paired tests across steps 35–49. Both imbalance corrections diverge significantly from standard BCE baseline (C0).")
else:
    st.warning("Wilcoxon results not found.")
