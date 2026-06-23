"""
SmartRank AI — Redrob Hackathon Ranking Engine
================================================
Architecture: Hybrid Multi-Signal Scoring (CPU-only, <5 min for 100K candidates)

Signals:
  1. JD Semantic Match   (TF-IDF cosine on career text)       weight=0.28
  2. Core Skills Match   (proficiency+duration weighted)      weight=0.24
  3. Title/Role Match    (JD-aware role scoring)              weight=0.18
  4. Experience Fit      (years + career trajectory)          weight=0.15
  5. Behavioral Signal   (Redrob platform engagement)         weight=0.15

Penalty modifiers:
  - Honeypot detection (impossible profiles)
  - Consulting-only background
  - Long inactivity
  - Low response rate
  - Pure research role
"""

import json, re, math, csv
from datetime import datetime, date
from collections import defaultdict
from typing import List, Dict, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── JD-derived constants (from the Senior AI Engineer JD) ────────────

# Core skills the JD REQUIRES
JD_CORE_SKILLS = {
    # MUST HAVE
    "embeddings": 10, "sentence-transformers": 10, "vector search": 10,
    "retrieval": 10, "ranking": 10, "semantic search": 10,
    "pinecone": 9, "weaviate": 9, "qdrant": 9, "milvus": 9,
    "faiss": 9, "opensearch": 9, "elasticsearch": 9,
    "python": 8, "ndcg": 9, "mrr": 9, "evaluation framework": 9,
    "hybrid search": 9, "dense retrieval": 9, "bm25": 8,
    # STRONG PLUS
    "nlp": 7, "llm": 7, "fine-tuning": 7, "rag": 8,
    "lora": 6, "qlora": 6, "peft": 6, "transformers": 7,
    "pytorch": 6, "tensorflow": 5, "huggingface": 7,
    "recommendation system": 7, "search": 7,
    "xgboost": 5, "learning to rank": 8, "ltr": 7,
    "machine learning": 5, "deep learning": 5,
    "a/b testing": 6, "production ml": 7, "mlops": 6,
    # GOOD TO HAVE
    "distributed systems": 4, "inference optimization": 4,
    "open source": 4, "information retrieval": 8,
    "bert": 6, "openai": 4, "langchain": 2,
    "e5": 6, "bge": 6, "reranking": 7,
}

# Skill aliases (normalize names)
SKILL_ALIASES = {
    "sentence transformers": "sentence-transformers",
    "sentence_transformers": "sentence-transformers",
    "vector db": "vector search", "vector database": "vector search",
    "vector store": "vector search",
    "semantic similarity": "semantic search",
    "information retrieval": "retrieval",
    "candidate ranking": "ranking",
    "re-ranking": "reranking",
    "large language models": "llm", "large language model": "llm",
    "llms": "llm", "gpt": "llm",
    "fine tuning": "fine-tuning", "finetuning": "fine-tuning",
    "retrieval augmented generation": "rag",
    "natural language processing": "nlp",
    "natural language understanding": "nlp",
    "ml": "machine learning",
    "dl": "deep learning",
    "recommendation": "recommendation system",
    "recommender": "recommendation system",
    "ab testing": "a/b testing",
    "a/b test": "a/b testing",
    "elasticsearch": "elasticsearch",
    "elastic search": "elasticsearch",
    "open search": "opensearch",
}

# Role/title alignment with JD
GOOD_TITLES = {
    "senior ai engineer": 10, "ai engineer": 9, "ml engineer": 9,
    "machine learning engineer": 9, "senior ml engineer": 10,
    "applied scientist": 8, "applied ml": 8,
    "search engineer": 9, "nlp engineer": 9,
    "data scientist": 6, "senior data scientist": 7,
    "software engineer": 4, "backend engineer": 3,
    "research engineer": 7, "ai researcher": 6,
    "staff engineer": 6, "principal engineer": 6,
    "tech lead": 5,
}

# Red flags from JD ("things we explicitly do NOT want")
BAD_COMPANIES_ONLY = {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"}
PURE_CONSULTING = {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
                   "hcl", "tech mahindra", "mphasis", "hexaware", "l&t infotech",
                   "mindtree", "persistent systems"}

BAD_TITLES = {
    "marketing manager", "hr manager", "content writer", "graphic designer",
    "accountant", "mechanical engineer", "civil engineer", "sales executive",
    "customer support", "project manager", "operations manager",
    "business analyst", "product designer",
}

# JD text for semantic matching
JD_TEXT = """
Senior AI Engineer Founding Team Redrob AI Series A AI native talent intelligence platform
Pune Noida India Hybrid 5 9 years experience
embedding retrieval ranking systems vector database hybrid search LLM fine-tuning
production ML systems semantic search candidate job matching
sentence transformers OpenAI embeddings BGE E5 similar models
Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS
evaluation frameworks NDCG MRR MAP offline online A/B testing
Python strong code quality production deployment
NLP information retrieval recommendation systems
LLM fine-tuning LoRA QLoRA PEFT learning to rank XGBoost
product company startup scrappy ship working ranker
6-8 years applied ML AI roles product companies
shipped end-to-end ranking search recommendation system real users meaningful scale
hybrid dense retrieval evaluation offline online LLM integration fine-tune prompt
active Redrob platform job market
not consulting TCS Infosys Wipro Accenture title chaser framework enthusiast
not pure research academic not computer vision speech robotics
writes production code last 18 months
"""

PROFICIENCY_WEIGHT = {"beginner": 0.4, "intermediate": 0.7, "advanced": 0.9, "expert": 1.0}

PREFERRED_LOCATIONS = {"pune", "noida", "hyderabad", "mumbai", "delhi", "bengaluru",
                       "bangalore", "gurgaon", "gurugram", "delhi ncr"}


class SmartRankEngine:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words="english",
            max_features=8000, sublinear_tf=True,
        )
        self.today = datetime.today().date()

    def _normalize_skill(self, skill_name: str) -> str:
        s = skill_name.lower().strip()
        return SKILL_ALIASES.get(s, s)

    def _build_candidate_text(self, c: Dict) -> str:
        parts = []
        p = c.get("profile", {})
        parts.append(p.get("summary", ""))
        parts.append(p.get("headline", ""))
        parts.append(p.get("current_title", ""))

        for ch in c.get("career_history", []):
            parts.append(ch.get("title", ""))
            parts.append(ch.get("description", ""))
            parts.append(ch.get("industry", ""))

        for sk in c.get("skills", []):
            name = sk.get("name", "")
            prof = sk.get("proficiency", "")
            if prof in ("advanced", "expert"):
                parts.append(name + " " + name)  # boost advanced skills
            else:
                parts.append(name)

        for cert in c.get("certifications", []):
            parts.append(cert.get("name", ""))

        for edu in c.get("education", []):
            parts.append(edu.get("field_of_study", ""))
            parts.append(edu.get("degree", ""))

        sigs = c.get("redrob_signals", {})
        for skill, score in sigs.get("skill_assessment_scores", {}).items():
            if score >= 60:
                parts.append(skill + " " + skill)

        return " ".join(parts)

    def _score_skills(self, c: Dict) -> float:
        skills = c.get("skills", {})
        sigs = c.get("redrob_signals", {})
        assessment_scores = sigs.get("skill_assessment_scores", {})

        total_jd_weight = sum(JD_CORE_SKILLS.values())
        earned = 0.0

        for sk in skills:
            raw_name = sk.get("name", "")
            norm = self._normalize_skill(raw_name)
            jd_weight = JD_CORE_SKILLS.get(norm, 0)
            if jd_weight == 0:
                # partial match
                for jd_skill in JD_CORE_SKILLS:
                    if jd_skill in norm or norm in jd_skill:
                        jd_weight = JD_CORE_SKILLS[jd_skill] * 0.5
                        break

            if jd_weight > 0:
                prof = PROFICIENCY_WEIGHT.get(sk.get("proficiency", "beginner"), 0.4)
                dur = sk.get("duration_months", 0)
                dur_factor = min(dur / 36, 1.0)  # max out at 3 years
                end_val = sk.get("endorsements", 0)
                endorse_factor = min(end_val / 20, 1.0)

                # Assessment score bonus
                assess_bonus = 0.0
                for aname, ascore in assessment_scores.items():
                    if self._normalize_skill(aname) == norm or norm in self._normalize_skill(aname):
                        assess_bonus = (ascore / 100) * 0.2
                        break

                skill_score = jd_weight * (0.4 * prof + 0.3 * dur_factor + 0.2 * endorse_factor + 0.1 + assess_bonus)
                earned += skill_score

        return min((earned / total_jd_weight) * 100 * 2.5, 100)  # scale up

    def _score_title_role(self, c: Dict) -> float:
        title = c.get("profile", {}).get("current_title", "").lower().strip()

        # Check bad titles first
        for bt in BAD_TITLES:
            if bt in title:
                return 5.0

        # Check good titles
        best = 0.0
        for gt, score in GOOD_TITLES.items():
            if gt in title or title in gt:
                best = max(best, score * 10)

        if best > 0:
            return min(best, 100)

        # Partial title scoring
        if any(w in title for w in ["ai", "ml", "machine learning", "data science", "nlp", "search"]):
            return 45.0
        if any(w in title for w in ["engineer", "developer", "architect", "scientist"]):
            return 25.0
        return 10.0

    def _score_experience(self, c: Dict) -> float:
        yoe = c.get("profile", {}).get("years_of_experience", 0)
        history = c.get("career_history", [])

        # JD wants 5-9 years
        if 5 <= yoe <= 9:
            years_score = 100
        elif 4 <= yoe < 5:
            years_score = 80
        elif 9 < yoe <= 12:
            years_score = 85
        elif 3 <= yoe < 4:
            years_score = 60
        elif yoe > 12:
            years_score = 70
        else:
            years_score = max(yoe * 10, 10)

        # Career trajectory
        has_product_company = False
        all_consulting = True
        has_ai_title = False
        total_ai_months = 0

        for ch in history:
            comp = ch.get("company", "").lower()
            role = ch.get("title", "").lower()
            industry = ch.get("industry", "").lower()
            dur = ch.get("duration_months", 0)

            if comp not in PURE_CONSULTING:
                all_consulting = False
            if comp not in PURE_CONSULTING or "product" in industry:
                has_product_company = True

            if any(w in role for w in ["ai", "ml", "machine learning", "data scientist",
                                        "nlp", "search", "research"]):
                has_ai_title = True
                total_ai_months += dur

        trajectory_score = 50
        if has_product_company: trajectory_score += 20
        if has_ai_title: trajectory_score += 20
        if total_ai_months >= 36: trajectory_score += 10

        # Notice period (JD wants <30 days)
        notice = c.get("redrob_signals", {}).get("notice_period_days", 90)
        if notice <= 30: notice_score = 100
        elif notice <= 60: notice_score = 70
        elif notice <= 90: notice_score = 50
        else: notice_score = 30

        return (years_score * 0.5 + trajectory_score * 0.35 + notice_score * 0.15)

    def _score_behavioral(self, c: Dict) -> float:
        sigs = c.get("redrob_signals", {})

        # Active/available signals
        open_to_work = 1.0 if sigs.get("open_to_work_flag", False) else 0.4

        # Last active date
        last_active_str = sigs.get("last_active_date", "2020-01-01")
        try:
            last_active = datetime.strptime(last_active_str, "%Y-%m-%d").date()
            days_ago = (self.today - last_active).days
            if days_ago <= 7: activity_recency = 1.0
            elif days_ago <= 30: activity_recency = 0.85
            elif days_ago <= 60: activity_recency = 0.65
            elif days_ago <= 90: activity_recency = 0.45
            elif days_ago <= 180: activity_recency = 0.25
            else: activity_recency = 0.1
        except:
            activity_recency = 0.3

        # Response rate (recruiter response rate)
        rr = sigs.get("recruiter_response_rate", 0)
        response_score = rr  # already 0-1

        # Avg response time (lower=better)
        avg_resp_time = sigs.get("avg_response_time_hours", 200)
        if avg_resp_time <= 4: resp_time_score = 1.0
        elif avg_resp_time <= 24: resp_time_score = 0.8
        elif avg_resp_time <= 72: resp_time_score = 0.6
        else: resp_time_score = max(0.1, 1 - avg_resp_time / 500)

        # Profile completeness
        completeness = sigs.get("profile_completeness_score", 0) / 100

        # Interview completion rate
        interview_rate = sigs.get("interview_completion_rate", 0)

        # Saved by recruiters (validation of profile quality)
        saved = min(sigs.get("saved_by_recruiters_30d", 0) / 10, 1.0)

        # GitHub activity
        github = sigs.get("github_activity_score", -1)
        if github == -1: github_score = 0.3
        else: github_score = github / 100

        # Verified signals (trust)
        verified = 0.5
        if sigs.get("verified_email", False): verified += 0.25
        if sigs.get("verified_phone", False): verified += 0.25

        score = (
            open_to_work     * 15 +
            activity_recency * 20 +
            response_score   * 20 +
            resp_time_score  * 10 +
            completeness     * 10 +
            interview_rate   * 10 +
            saved            * 5  +
            github_score     * 5  +
            verified         * 5
        )
        return min(score * 100 / 100, 100)

    def _detect_honeypot(self, c: Dict) -> bool:
        """Detect impossible/honeypot profiles."""
        history = c.get("career_history", [])
        skills = c.get("skills", [])
        yoe = c.get("profile", {}).get("years_of_experience", 0)

        # Check: company founding date vs experience duration
        for ch in history:
            start = ch.get("start_date", "")
            dur = ch.get("duration_months", 0)
            if start:
                try:
                    start_year = int(start[:4])
                    # Founded very recently but long duration listed
                    if 2024 - start_year < 1 and dur > 24:
                        return True
                except:
                    pass

        # Check: expert in 10+ skills with 0 duration
        zero_dur_experts = [s for s in skills
                            if s.get("proficiency") == "expert" and s.get("duration_months", 0) == 0]
        if len(zero_dur_experts) >= 5:
            return True

        # Check: massive skill list with 0 endorsements across all
        if len(skills) > 15 and all(s.get("endorsements", 0) == 0 for s in skills):
            return True

        return False

    def _is_consulting_only(self, c: Dict) -> bool:
        history = c.get("career_history", [])
        if not history:
            return False
        non_consulting = [ch for ch in history
                          if ch.get("company", "").lower() not in PURE_CONSULTING]
        return len(non_consulting) == 0

    def _location_bonus(self, c: Dict) -> float:
        loc = c.get("profile", {}).get("location", "").lower()
        country = c.get("profile", {}).get("country", "").lower()
        relocate = c.get("redrob_signals", {}).get("willing_to_relocate", False)

        if any(city in loc for city in PREFERRED_LOCATIONS):
            return 1.05
        if country == "india" and relocate:
            return 1.02
        if country == "india":
            return 1.0
        return 0.92  # outside India — JD says case-by-case

    def _generate_reasoning(self, c: Dict, scores: Dict, final: float) -> str:
        p = c.get("profile", {})
        sigs = c.get("redrob_signals", {})
        skills = [s["name"] for s in c.get("skills", [])
                  if s.get("proficiency") in ("advanced", "expert")][:4]
        title = p.get("current_title", "")
        yoe = p.get("years_of_experience", 0)
        rr = sigs.get("recruiter_response_rate", 0)
        notice = sigs.get("notice_period_days", 90)
        last_active = sigs.get("last_active_date", "")
        loc = p.get("location", "")

        parts = []
        parts.append(f"{title} with {yoe:.1f} yrs")

        if skills:
            parts.append(f"skills: {', '.join(skills[:3])}")

        if scores["skills"] >= 60:
            parts.append("strong AI/ML skill match")
        elif scores["skills"] >= 35:
            parts.append("partial AI skill overlap")

        if scores["title"] >= 70:
            parts.append("role title aligns well")
        elif scores["title"] <= 15:
            parts.append("role title is a poor fit")

        if rr >= 0.6:
            parts.append(f"high engagement ({rr:.0%} response rate)")
        elif rr <= 0.2:
            parts.append(f"low response rate ({rr:.0%})")

        if notice <= 30:
            parts.append("immediate/short notice")
        elif notice > 90:
            parts.append(f"long notice ({notice}d)")

        if last_active:
            try:
                days = (self.today - datetime.strptime(last_active, "%Y-%m-%d").date()).days
                if days > 120:
                    parts.append(f"inactive {days}d")
            except:
                pass

        return "; ".join(parts) + "."

    def rank(self, candidates: List[Dict], top_n: int = 100) -> List[Dict]:
        print(f"[SmartRank] Processing {len(candidates):,} candidates...")

        # Build corpus for TF-IDF
        print("[SmartRank] Building TF-IDF index...")
        cand_texts = [self._build_candidate_text(c) for c in candidates]
        corpus = [JD_TEXT] + cand_texts
        tfidf_matrix = self.vectorizer.fit_transform(corpus)
        jd_vec = tfidf_matrix[0]
        cand_vecs = tfidf_matrix[1:]

        print("[SmartRank] Computing semantic similarities...")
        # Batch cosine similarity
        batch_size = 5000
        sem_scores = np.zeros(len(candidates))
        for i in range(0, len(candidates), batch_size):
            batch = cand_vecs[i:i+batch_size]
            sims = cosine_similarity(jd_vec, batch)[0]
            sem_scores[i:i+batch_size] = sims

        # Normalize semantic scores to 0-100
        max_sim = sem_scores.max()
        if max_sim > 0:
            sem_scores = (sem_scores / max_sim) * 100

        print("[SmartRank] Computing multi-signal scores...")
        results = []
        for i, c in enumerate(candidates):
            cid = c.get("candidate_id", "")

            # Honeypot check
            if self._detect_honeypot(c):
                results.append({
                    "candidate_id": cid,
                    "score": 0.001,
                    "scores": {},
                    "reasoning": "Honeypot detected — profile signals are inconsistent.",
                    "candidate": c,
                })
                continue

            sem   = float(sem_scores[i])
            skill = self._score_skills(c)
            title = self._score_title_role(c)
            exp   = self._score_experience(c)
            behav = self._score_behavioral(c)

            scores = {"semantic": sem, "skills": skill, "title": title,
                      "experience": exp, "behavioral": behav}

            # Weighted composite
            raw = (sem * 0.28 + skill * 0.24 + title * 0.18 +
                   exp * 0.15 + behav * 0.15)

            # Modifiers
            final = raw

            # Location bonus/penalty
            final *= self._location_bonus(c)

            # Consulting-only penalty (JD explicitly says so)
            if self._is_consulting_only(c):
                final *= 0.70

            # Bad title heavy penalty
            if title <= 10:
                final *= 0.50

            # Very inactive penalty
            sigs = c.get("redrob_signals", {})
            last_active_str = sigs.get("last_active_date", "2020-01-01")
            try:
                days = (self.today - datetime.strptime(last_active_str, "%Y-%m-%d").date()).days
                if days > 180: final *= 0.75
                elif days > 90: final *= 0.88
            except:
                pass

            # Very low response penalty
            rr = sigs.get("recruiter_response_rate", 1.0)
            if rr < 0.05: final *= 0.85

            # Not open to work penalty
            if not sigs.get("open_to_work_flag", True):
                final *= 0.80

            # Salary mismatch (JD is Series A, likely 20-40 LPA)
            sal = sigs.get("expected_salary_range_inr_lpa", {})
            sal_min = sal.get("min", 0)
            if sal_min > 60: final *= 0.90  # way too expensive

            reasoning = self._generate_reasoning(c, scores, final)

            results.append({
                "candidate_id": cid,
                "score": round(final / 100, 4),
                "scores": scores,
                "reasoning": reasoning,
                "candidate": c,
            })

        # Sort by score descending
        results.sort(key=lambda x: (-x["score"], x["candidate_id"]))

        # Assign ranks and ensure unique scores (tiny epsilon for ties)
        top = results[:top_n]
        for i, r in enumerate(top):
            r["rank"] = i + 1

        print(f"[SmartRank] Done! Top candidate: {top[0]['candidate']['profile'].get('current_title','')} "
              f"| Score: {top[0]['score']:.4f}")
        return top


def load_candidates(path: str) -> List[Dict]:
    candidates = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"Loaded {len(candidates):,} candidates from {path}")
    return candidates


def write_submission(results: List[Dict], out_path: str, team_id: str = "monu_gautam"):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for r in results:
            writer.writerow([r["candidate_id"], r["rank"],
                             f"{r['score']:.4f}", r["reasoning"]])
    print(f"Submission written to {out_path}")


if __name__ == "__main__":
    import argparse, time
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="data/candidates.jsonl")
    parser.add_argument("--out", default="output/submission.csv")
    parser.add_argument("--top", type=int, default=100)
    args = parser.parse_args()

    t0 = time.time()
    candidates = load_candidates(args.candidates)
    engine = SmartRankEngine()
    results = engine.rank(candidates, top_n=args.top)
    write_submission(results, args.out)
    print(f"\nTotal time: {time.time()-t0:.1f}s")
    print(f"\nTOP 10 CANDIDATES:")
    print("-" * 90)
    for r in results[:10]:
        p = r["candidate"]["profile"]
        print(f"#{r['rank']:3d} | {p.get('current_title','')[:35]:35s} | "
              f"{p.get('years_of_experience',0):4.1f}yrs | "
              f"Score: {r['score']:.4f} | {p.get('location','')}")
