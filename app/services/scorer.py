from app.schemas.analysis import ScoreBreakdown, SkillMatchItem
from app.schemas.job import ParsedJob
from app.schemas.resume import ParsedResume
from app.services.embeddings import EmbeddingService

MATCH_THRESHOLD = 0.70
PARTIAL_THRESHOLD = 0.48

REQUIRED_WEIGHT = 0.55
PREFERRED_WEIGHT = 0.15
EXPERIENCE_WEIGHT = 0.30

SKILL_ALIASES = {
    "llm": "large language models",
    "llms": "large language models",
    "nlp": "natural language processing",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "dsa": "data structures and algorithms",
    "rag": "retrieval augmented generation",
    "agentic workflows": "ai agents",
}


def normalize_skill(skill: str) -> str:
    cleaned = skill.strip().lower()
    return SKILL_ALIASES.get(cleaned, cleaned)


def deduplicate_skills(skills: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for skill in skills:
        norm = normalize_skill(skill)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(skill.strip())
    return result


class CompatibilityScorer:
    def __init__(self, embedder: EmbeddingService) -> None:
        self.embedder = embedder

    def _collect_resume_skills(self, resume: ParsedResume) -> list[str]:
        skills = [s.strip() for s in resume.skills if s.strip()]
        for project in resume.projects:
            for tech in project.tech_stack:
                if tech.strip():
                    skills.append(tech.strip())
        return deduplicate_skills(skills)

    def _build_resume_experience_text(self, resume: ParsedResume) -> str:
        parts: list[str] = []
        if resume.summary:
            parts.append(resume.summary)
        for exp in resume.experience:
            parts.append(f"{exp.role} at {exp.company}: {' '.join(exp.highlights)}")
        for proj in resume.projects:
            parts.append(f"{proj.name}: {' '.join(proj.highlights)}")
        return " ".join(parts).strip()

    def _score_skill_list(
        self, target_skills: list[str], resume_skills: list[str]
    ) -> tuple[float, list[SkillMatchItem]]:
        target_skills = deduplicate_skills(target_skills)
        if not target_skills:
            return 1.0, []
        if not resume_skills:
            items = [
                SkillMatchItem(skill=s, status="missing") for s in target_skills
            ]
            return 0.0, items

        norm_targets = [normalize_skill(s) for s in target_skills]
        norm_resume = [normalize_skill(s) for s in resume_skills]
        resume_norm_map = {n: orig for n, orig in zip(norm_resume, resume_skills)}

        matrix = self.embedder.similarity_matrix(norm_targets, norm_resume)
        items: list[SkillMatchItem] = []
        total_credit = 0.0

        for idx, target in enumerate(target_skills):
            norm_t = norm_targets[idx]

            # Exact normalized match check first (handles acronyms like LLMs <-> Large Language Models)
            if norm_t in resume_norm_map:
                best_match = resume_norm_map[norm_t]
                best_sim = 1.0
                status = "matched"
                total_credit += 1.0
            else:
                row = matrix[idx]
                best_col = int(row.argmax())
                best_sim = float(row[best_col])
                best_match = resume_skills[best_col]

                if best_sim >= MATCH_THRESHOLD:
                    status = "matched"
                    total_credit += 1.0
                elif best_sim >= PARTIAL_THRESHOLD:
                    status = "partial"
                    total_credit += 0.5
                else:
                    status = "missing"

            items.append(
                SkillMatchItem(
                    skill=target,
                    best_resume_match=best_match,
                    similarity=round(max(0.0, min(1.0, best_sim)), 4),
                    status=status,
                )
            )

        return total_credit / len(target_skills), items

    def score(self, resume: ParsedResume, job: ParsedJob) -> ScoreBreakdown:
        resume_skills = self._collect_resume_skills(resume)

        req_ratio, req_items = self._score_skill_list(
            job.required_skills, resume_skills
        )
        pref_ratio, pref_items = self._score_skill_list(
            job.preferred_skills, resume_skills
        )

        resume_exp_text = self._build_resume_experience_text(resume)
        jd_resp_text = " ".join(job.responsibilities).strip() or (
            f"{job.title} requiring {' '.join(job.required_skills)}"
        )
        exp_sim = self.embedder.cosine_similarity(resume_exp_text, jd_resp_text)

        overall = (
            REQUIRED_WEIGHT * req_ratio
            + PREFERRED_WEIGHT * pref_ratio
            + EXPERIENCE_WEIGHT * exp_sim
        ) * 100.0

        all_items = req_items + pref_items
        matched = [i for i in all_items if i.status == "matched"]
        partial = [i for i in all_items if i.status == "partial"]
        missing = [i for i in all_items if i.status == "missing"]

        return ScoreBreakdown(
            overall_score=round(overall, 1),
            required_skills_score=round(req_ratio * 100.0, 1),
            preferred_skills_score=round(pref_ratio * 100.0, 1),
            experience_alignment_score=round(exp_sim * 100.0, 1),
            matched_skills=matched,
            partial_skills=partial,
            missing_skills=missing,
        )