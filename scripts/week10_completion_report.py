"""Week 10 artifact inventory, not a certification of completed experiments."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def main():
    for c in ["C0","C1","C2"]:
        path=ROOT/f"results/v2/explanations/pgexplainer/{c}_pgexplainer.json"
        if not path.exists():
            print(c,"MISSING pilot artifact");continue
        try:
            data=json.loads(path.read_text());rows=data.get("all_explanations",[])
            print(c,"stored edge-pilot records:",len(rows),"unique transactions:",len({r["tx_id"] for r in rows}))
        except (ValueError,KeyError,TypeError) as exc:print(c,"INVALID artifact:",exc)
    path=ROOT/"explanations/sample_cohort.json"
    if path.exists():print("Declared cohort:",json.loads(path.read_text()))
    print("Inventory only: real-data regeneration and matched-target/cohort validity are not certified.")
if __name__=="__main__":main()
