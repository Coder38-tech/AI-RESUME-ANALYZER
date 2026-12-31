from dataclasses import dataclass, field

from app.schemas.resume import ParsedResume


@dataclass
class ResumeChunk:
    chunk_id: str
    section: str  # "summary", "experience", "project", "education", "skills"
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def chunk_resume(resume: ParsedResume, resume_id: str = "default") -> list[ResumeChunk]:
    chunks: list[ResumeChunk] = []
    idx = 0

    if resume.summary.strip():
        chunks.append(
            ResumeChunk(
                chunk_id=f"{resume_id}_summary_{idx}",
                section="summary",
                title="Professional Summary",
                text=resume.summary.strip(),
                metadata={"resume_id": resume_id},
            )
        )
        idx += 1

    if resume.skills:
        chunks.append(
            ResumeChunk(
                chunk_id=f"{resume_id}_skills_{idx}",
                section="skills",
                title="Technical Skills",
                text="Skills: " + ", ".join(s.strip() for s in resume.skills if s.strip()),
                metadata={"resume_id": resume_id},
            )
        )
        idx += 1

    for exp in resume.experience:
        header = f"{exp.role} at {exp.company} ({exp.duration})".strip()
        for bullet in exp.highlights:
            if bullet.strip():
                chunks.append(
                    ResumeChunk(
                        chunk_id=f"{resume_id}_exp_{idx}",
                        section="experience",
                        title=header,
                        text=f"{header}: {bullet.strip()}",
                        metadata={"resume_id": resume_id, "company": exp.company},
                    )
                )
                idx += 1

    for proj in resume.projects:
        tech_str = ", ".join(proj.tech_stack)
        header = f"Project: {proj.name} [{tech_str}]" if tech_str else f"Project: {proj.name}"
        for bullet in proj.highlights:
            if bullet.strip():
                chunks.append(
                    ResumeChunk(
                        chunk_id=f"{resume_id}_proj_{idx}",
                        section="project",
                        title=proj.name,
                        text=f"{header}: {bullet.strip()}",
                        metadata={
                            "resume_id": resume_id,
                            "project_name": proj.name,
                            "tech_stack": tech_str,
                        },
                    )
                )
                idx += 1

    for edu in resume.education:
        edu_text = f"{edu.degree}, {edu.institution} ({edu.year})".strip()
        if edu_text:
            chunks.append(
                ResumeChunk(
                    chunk_id=f"{resume_id}_edu_{idx}",
                    section="education",
                    title=edu.institution or "Education",
                    text=edu_text,
                    metadata={"resume_id": resume_id},
                )
            )
            idx += 1

    return chunks