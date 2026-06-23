"""
SmartRank AI — Main Entry Point
================================
Usage:
    python rank.py --candidates ./data/candidates.jsonl --out ./output/submission.csv
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from ranker import SmartRankEngine, load_candidates, write_submission


def main():
    parser = argparse.ArgumentParser(description="SmartRank AI — Candidate Ranking Engine")
    parser.add_argument("--candidates", default="data/candidates.jsonl",
                        help="Path to candidates.jsonl file")
    parser.add_argument("--out", default="output/submission.csv",
                        help="Output CSV path")
    parser.add_argument("--top", type=int, default=100,
                        help="Number of top candidates to return")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print("=" * 60)
    print("  SmartRank AI — India Runs Ideathon 2026")
    print("  Challenge 1: The Data & AI Challenge")
    print("=" * 60)

    candidates = load_candidates(args.candidates)
    engine = SmartRankEngine()
    results = engine.rank(candidates, top_n=args.top)
    write_submission(results, args.out)

    print("\nTOP 10 CANDIDATES:")
    print("-" * 90)
    for r in results[:10]:
        p = r["candidate"]["profile"]
        print(f"#{r['rank']:3d} | Score: {r['score']:.4f} | "
              f"{p.get('current_title','')[:35]:35s} | "
              f"{p.get('years_of_experience',0):.1f}yrs | "
              f"{p.get('location','')}")

    print(f"\nSubmission saved to: {args.out}")
    print("Run: python validate_submission.py output/submission.csv")


if __name__ == "__main__":
    main()
