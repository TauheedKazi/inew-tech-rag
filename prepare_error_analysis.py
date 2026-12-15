import json
from pathlib import Path
import pandas as pd


def main() -> None:
    eval_dir = Path("data/eval")
    cand_path = eval_dir / "failure_candidates.json"
    per_q_path = eval_dir / "eval_per_query.csv"

    if not cand_path.exists():
        raise FileNotFoundError(f"Missing {cand_path}. Run run_eval.py first.")

    with open(cand_path, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    df_cand = pd.DataFrame(candidates)
    if not df_cand.empty:
        if "query_type" in df_cand.columns:
            df_cand = df_cand.groupby("query_type", group_keys=False).head(7).head(25).copy()
        else:
            df_cand = df_cand.head(25).copy()
        df_cand["root_cause"] = ""  # Fill with: filtering | chunking | ranking | graph | generation
        df_cand["notes"] = ""
        df_cand.to_csv(eval_dir / "error_analysis_25.csv", index=False)
        print(f"Wrote {len(df_cand)} failure cases to {eval_dir / 'error_analysis_25.csv'}")
    else:
        print("No failure_candidates found to export.")

    if per_q_path.exists():
        df_all = pd.read_csv(per_q_path)
        sub_pool = df_all[df_all["pipeline"] == "hybrid_filtered_reranked"]
        if sub_pool.empty:
            sub_pool = df_all
        sub = sub_pool.sample(n=min(30, len(sub_pool)), random_state=42).copy()
        sub["human_correct"] = ""
        sub["human_abstain_correct"] = ""
        sub["faithful_to_context"] = ""
        sub.to_csv(eval_dir / "manual_check_30.csv", index=False)
        print(f"Wrote {len(sub)} validation cases to {eval_dir / 'manual_check_30.csv'}")


if __name__ == "__main__":
    main()