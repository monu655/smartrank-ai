# SmartRank AI — Redrob Intelligent Candidate Discovery & Ranking

**Submission for: India Runs Ideathon 2026 — Challenge 1 (Data & AI Track)**

> *"Build an AI system that ranks candidates the way a great recruiter would — not by matching keywords, but by actually understanding who fits the role."*

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run ranker (produces submission.csv)
python rank.py --candidates ./data/candidates.jsonl --out ./output/submission.csv

# Validate submission
python validate_submission.py ./output/submission.csv
```

**Runtime:** ~75 seconds for 100,000 candidates on CPU (16 GB RAM, no GPU needed)

---

## Architecture — SmartRank AI

SmartRank AI is a **hybrid multi-signal ranking system** that combines semantic understanding with structured profile scoring and behavioral signals from the Redrob platform.

### Why Not Pure Keyword Matching?

The JD explicitly warns: *"The right answer is not 'find candidates whose skills section contains the most AI keywords.' That's a trap."*

A Marketing Manager with 9 AI keywords listed is NOT a fit. A Backend Engineer who built a vector search system at a product company IS a fit. SmartRank is designed to understand this difference.

---

## Scoring Architecture

### 5 Signals, Weighted Ensemble

| Signal | Weight | What it measures |
|--------|--------|-----------------|
| **Semantic Match** | 28% | TF-IDF cosine similarity between full career text and JD |
| **Skills Match** | 24% | Proficiency × duration × endorsements × assessment scores |
| **Title/Role Fit** | 18% | JD-aligned role scoring with explicit bad-title penalties |
| **Experience Fit** | 15% | Years in range, career trajectory, product company history |
| **Behavioral Signal** | 15% | Redrob platform engagement, recency, response rate |

### Signal 1: Semantic Similarity (28%)

Uses TF-IDF with bigrams (n-gram range 1-2) on enriched candidate text:
- Profile summary + headline
- All career history descriptions (the *what they built*, not just titles)
- Advanced/expert skills boosted 2x in text
- Skills with high assessment scores boosted

**Why TF-IDF over dense embeddings?**
- Runs in ~20s on 100K candidates (CPU-only, no model download)
- Domain-specific terms (FAISS, Qdrant, NDCG) have high IDF scores naturally
- Satisfies the 5-minute compute constraint without compromise

### Signal 2: Skills Match (24%)

Every JD skill has a weight (1-10). Each candidate skill is scored as:

```
skill_score = jd_weight × (0.4×proficiency + 0.3×duration_factor + 0.2×endorsement_factor + 0.1×base + assessment_bonus)
```

- `proficiency`: beginner=0.4, intermediate=0.7, advanced=0.9, expert=1.0
- `duration_factor`: months/36, capped at 1.0 (3 years max)
- `endorsement_factor`: endorsements/20, capped at 1.0
- `assessment_bonus`: up to 0.2 from Redrob skill assessment scores

**This avoids keyword stuffing:** A candidate with "RAG" listed as *beginner* with 0 months and 0 endorsements scores far lower than one with *advanced* proficiency + 24 months + 15 endorsements.

### Signal 3: Title/Role Fit (18%)

JD-aligned role taxonomy:
- ✅ "Senior AI Engineer", "ML Engineer", "NLP Engineer" → 80-100 points
- 🔵 "Data Scientist", "Research Engineer" → 50-70 points
- ⚠️ "Software Engineer", "Backend Engineer" → 25-35 points
- ❌ "Marketing Manager", "HR Manager", "Accountant" → 5 points → 50% penalty multiplier

This is the **trap detector** — candidates with all AI keywords but a non-technical title are explicitly downranked.

### Signal 4: Experience Fit (15%)

- **Years in range** (JD: 5-9 years): exact range = 100, ±1yr = 80-85, far off = scaled down
- **Career trajectory**: product company history (+20), AI title in history (+20), 3+ years AI work (+10)
- **Notice period**: ≤30 days = 100, ≤60 = 70, >90 = 30

### Signal 5: Behavioral Signal (15%)

Direct use of Redrob's 23 platform signals:

| Signal | Weight in behavioral score |
|--------|---------------------------|
| Activity recency (last_active_date) | 20% |
| Recruiter response rate | 20% |
| Open to work flag | 15% |
| Profile completeness | 10% |
| Avg response time | 10% |
| Interview completion rate | 10% |
| Saved by recruiters 30d | 5% |
| GitHub activity score | 5% |
| Verified email + phone | 5% |

---

## Penalty Modifiers

After computing the weighted composite, multipliers are applied:

| Condition | Multiplier |
|-----------|-----------|
| Consulting-only career (TCS/Infosys/Wipro etc.) | ×0.70 |
| Bad title (Marketing, HR, Accountant, etc.) | ×0.50 |
| Inactive 90-180 days | ×0.88 |
| Inactive 180+ days | ×0.75 |
| Response rate < 5% | ×0.85 |
| Not open to work | ×0.80 |
| Salary expectation > 60 LPA | ×0.90 |
| Outside India, unwilling to relocate | ×0.92 |
| Location in preferred cities (Pune/Noida/Hyderabad) | ×1.05 |

---

## Honeypot Detection

The dataset contains ~80 honeypot candidates with impossible profiles. SmartRank detects them via:

1. **Duration impossibility**: Company started <1 year ago but role duration > 24 months
2. **Expert skills with zero usage**: 5+ "expert" skills with 0 months duration
3. **Suspiciously clean endorsements**: 15+ skills with 0 endorsements across all

Detected honeypots receive score = 0.001 and are ranked at the bottom.

---

## What SmartRank Does NOT Do

- ❌ No LLM API calls during ranking (satisfies compute constraint)
- ❌ No GPU usage
- ❌ No network calls during ranking
- ❌ No keyword stuffing rewarding (proficiency + duration + endorsements prevent this)
- ❌ No pure title/keyword matching

---

## Project Structure

```
SmartRankAI/
├── rank.py                      # Main entry point
├── src/
│   └── ranker.py                # Core SmartRankEngine class
├── data/
│   └── candidates.jsonl         # 100K candidate profiles
├── output/
│   └── submission.csv           # Final ranked output (top 100)
├── validate_submission.py       # Official validator (from organizers)
├── submission_metadata.yaml     # Team/submission metadata
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

---

## Requirements

```
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
```

No GPU. No external API calls. No model downloads.

---

## Reproduce Command

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./output/submission.csv
```

---

## Team

- **Name:** Monu Gautam
- **Track:** Challenge 1 — The Data & AI Challenge
- **Event:** India Runs Ideathon 2026 | Redrob AI | Hack2skill

---

## Methodology Summary

SmartRank AI is a hybrid ranking system combining TF-IDF semantic matching (28%), weighted skill scoring with proficiency/duration/endorsement signals (24%), JD-aligned title scoring with explicit bad-title penalties (18%), career trajectory and experience fit (15%), and Redrob platform behavioral signals (15%). The system explicitly handles the JD's stated traps: keyword stuffers are caught by the proficiency×duration scoring; non-technical candidates with AI keyword lists are caught by title penalty multipliers; consulting-only backgrounds receive a 0.7× multiplier; honeypots are detected via profile consistency checks. Runtime is ~75 seconds for 100K candidates on a 16 GB CPU machine with no network access.
