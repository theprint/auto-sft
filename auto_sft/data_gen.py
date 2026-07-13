"""LM Data Tools API client — dynamic data generation between training cycles.

Interfaces with LM Data Tools suite at http://10.0.0.150:8910 to generate
targeted training data based on evaluation gaps discovered during fine-tuning.

Tools available: Datapersona, Datawriter, Dataqa, Datathink, Dataconvo, Datamix,
                 Datadoubler, Databird, Reformat

Lifecycle: POST /api/jobs/{tool} → GET status → GET download
"""

import json
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import Request, urlopen


class DataTool(str, Enum):
    """Available LM Data Tools."""
    DATAPERSONA = "datapersona"   # Persona-specific dialogue generation
    DATAWRITER  = "datawriter"     # Instruction-response pairs from prompts
    DATAQA      = "dataqa"         # QA pairs from documents/texts
    DATATHINK   = "datathink"      # Chain-of-thought reasoning traces
    DATACONVO   = "dataconvo"      # Multi-turn conversations
    DATAMIX     = "datamix"        # Mix/blend multiple datasets
    DATADOUBLER  = "datadoubler"   # Augment existing data with variations
    DATABIRD    = "databird"       # Bird-style instruction tuning data
    REFORMAT    = "reformat"       # Reformat dataset to different schema


@dataclass
class DataGenJob:
    """Represents a data generation job."""
    tool: str
    job_id: Optional[str] = None
    status: str = "pending"  # pending → running → completed | failed
    params: Dict[str, Any] = field(default_factory=dict)
    download_url: Optional[str] = None
    result_path: Optional[Path] = None


@dataclass
class DataGenConfig:
    """Configuration for the LM Data Tools API client."""
    base_url: str = "http://10.0.0.150:8910"
    poll_interval_seconds: float = 10.0
    max_poll_attempts: int = 360  # ~1 hour at 10s intervals
    output_dir: Path = Path("Q:\\AutoSFT-v2\\data\\generated")


class LMDataToolsClient:
    """Client for the LM Data Tools API."""

    def __init__(self, config: Optional[DataGenConfig] = None):
        self.config = config or DataGenConfig()
        self._ensure_output_dir()

    def _ensure_output_dir(self):
        """Create output directory if it doesn't exist."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def _http_post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST to LM Data Tools API endpoint."""
        url = f"{self.config.base_url}{path}"
        data = json.dumps(payload).encode("utf-8")
        req = Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"API POST {path} failed: {e}")

    def _http_get(self, path: str) -> Dict[str, Any]:
        """GET from LM Data Tools API endpoint."""
        url = f"{self.config.base_url}{path}"
        req = Request(url, method="GET")
        try:
            with urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"API GET {path} failed: {e}")

    def submit_job(self, tool: str, params: Dict[str, Any]) -> DataGenJob:
        """Submit a data generation job.

        Args:
            tool: The tool name (e.g., 'datapersona', 'datawriter')
            params: Tool-specific parameters

        Returns:
            DataGenJob with the assigned job_id
        """
        path = f"/api/jobs/{tool}"
        result = self._http_post(path, params)

        job_id = result.get("job_id") or result.get("id")
        if not job_id:
            raise RuntimeError(f"No job ID in response from {path}: {result}")

        return DataGenJob(
            tool=tool,
            job_id=str(job_id),
            status="submitted",
            params=params,
        )

    def poll_job(self, job: DataGenJob) -> DataGenJob:
        """Poll a job until completion or timeout.

        Args:
            job: The DataGenJob to poll

        Returns:
            Updated DataGenJob with final status and download URL if completed
        """
        path = f"/api/jobs/{job.job_id}"

        for attempt in range(self.config.max_poll_attempts):
            result = self._http_get(path)
            job.status = result.get("status", "unknown")

            if job.status == "completed":
                download_path = result.get("download_url") or result.get("download")
                if download_path:
                    job.download_url = f"{self.config.base_url}{download_path}" if not download_path.startswith("http") else download_path
                return job

            if job.status in ("failed", "error"):
                raise RuntimeError(
                    f"Job {job.job_id} failed: {result.get('error', result)}"
                )

            time.sleep(self.config.poll_interval_seconds)

        raise TimeoutError(
            f"Job {job.job_id} timed out after {self.config.max_poll_attempts} polls "
            f"(status: {job.status})"
        )

    def download_job(self, job: DataGenJob) -> Path:
        """Download completed job output to local file.

        Args:
            job: Completed DataGenJob with download_url set

        Returns:
            Path to downloaded file
        """
        if not job.download_url:
            raise RuntimeError(f"No download URL for job {job.job_id}")

        # Derive filename from job ID + tool name
        safe_tool = job.tool.replace("/", "_")
        filename = f"{safe_tool}_{job.job_id}.jsonl"
        dest = self.config.output_dir / filename

        req = Request(job.download_url, method="GET")
        with urlopen(req, timeout=120) as resp:
            content = resp.read()
            dest.write_bytes(content)

        job.result_path = dest
        return dest

    def generate_and_wait(self, tool: str, params: Dict[str, Any]) -> Path:
        """Submit a job, wait for completion, and download result.

        Convenience method that chains submit → poll → download.

        Args:
            tool: The data generation tool name
            params: Tool-specific parameters

        Returns:
            Path to downloaded JSONL file
        """
        print(f"[data-gen] Submitting {tool} job...")
        job = self.submit_job(tool, params)
        print(f"[data-gen] Job submitted: {job.job_id}")

        print(f"[data-gen] Waiting for completion (polling every {self.config.poll_interval_seconds}s)...")
        job = self.poll_job(job)
        print(f"[data-gen] Job completed!")

        print(f"[data-gen] Downloading result...")
        dest = self.download_job(job)
        print(f"[data-gen] Saved to: {dest}")
        return dest

    # ── Convenience methods for common data generation patterns ───────────

    def generate_persona_data(
        self,
        persona_description: str,
        num_samples: int = 50,
        domain_hints: Optional[List[str]] = None,
    ) -> Path:
        """Generate persona-specific dialogue data.

        Args:
            persona_description: Description of the target persona/voice
            num_samples: Number of samples to generate
            domain_hints: Optional list of topic domains to cover

        Returns:
            Path to generated JSONL file
        """
        params = {
            "persona": persona_description,
            "num_samples": num_samples,
        }
        if domain_hints:
            params["domains"] = domain_hints
        return self.generate_and_wait(DataTool.DATAPERSONA.value, params)

    def generate_instruction_data(
        self,
        instructions_or_prompts: List[str],
        style: str = "instruction",
    ) -> Path:
        """Generate instruction-response pairs from prompts.

        Args:
            instructions_or_prompts: List of instructions/prompts to expand into data
            style: Output style ('instruction', 'qa', 'conversation')

        Returns:
            Path to generated JSONL file
        """
        return self.generate_and_wait(DataTool.DATAWRITER.value, {
            "prompts": instructions_or_prompts,
            "style": style,
        })

    def generate_qa_from_text(
        self,
        source_texts: List[str],
        questions_per_doc: int = 5,
    ) -> Path:
        """Generate QA pairs from source documents.

        Args:
            source_texts: List of document texts to extract QA from
            questions_per_doc: Number of questions per document

        Returns:
            Path to generated JSONL file
        """
        return self.generate_and_wait(DataTool.DATAQA.value, {
            "documents": source_texts,
            "questions_per_document": questions_per_doc,
        })

    def augment_existing_data(
        self,
        source_path: Path,
        multiplier: float = 2.0,
    ) -> Path:
        """Augment existing training data with variations (DataDoubler).

        Args:
            source_path: Path to existing JSONL file
            multiplier: How many times to multiply the dataset size

        Returns:
            Path to augmented JSONL file
        """
        content = source_path.read_text(encoding="utf-8")
        return self.generate_and_wait(DataTool.DATADOUBLER.value, {
            "source_data": content.splitlines(),
            "multiplier": multiplier,
        })

    def reformat_dataset(
        self,
        source_path: Path,
        target_format: str = "instruction",
    ) -> Path:
        """Reformat dataset to different schema.

        Args:
            source_path: Path to existing JSONL file
            target_format: Target format ('instruction', 'chatml', 'alpaca')

        Returns:
            Path to reformatted JSONL file
        """
        content = source_path.read_text(encoding="utf-8")
        return self.generate_and_wait(DataTool.REFORMAT.value, {
            "source_data": content.splitlines(),
            "target_format": target_format,
        })


# ── Gap analysis: generate targeted data based on eval weaknesses ─────────

@dataclass
class EvalGap:
    """Represents an evaluation gap that needs targeted data."""
    category: str  # e.g., "format_instructions", "factual_accuracy", "tone"
    severity: float  # 0.0-1.0, how badly this area is underperforming
    sample_prompts: List[str] = field(default_factory=list)


def analyze_eval_gaps(
    eval_results: List[Dict[str, Any]],
    threshold: float = 6.0,
) -> List[EvalGap]:
    """Analyze evaluation results to identify categories needing more data.

    This is a lightweight heuristic — it looks at per-sample scores and prompt
    patterns to infer what kinds of responses are underperforming.

    Args:
        eval_results: List of dicts with 'prompt', 'base_response', 'tuned_response', 'score'
        threshold: Scores below this trigger gap analysis

    Returns:
        List of EvalGap objects sorted by severity
    """
    gaps = {}  # category → {severity, prompts}

    for result in eval_results:
        score = result.get("score", 10)
        if score >= threshold:
            continue  # Good enough — no gap here

        prompt = result.get("prompt", "").lower()

        # Heuristic categorization based on prompt patterns
        category = "general"
        if any(w in prompt for w in ["reset", "password", "login", "account"]):
            category = "technical_instructions"
        elif any(w in prompt for w in ["time", "date", "weather", "today"]):
            category = "factual_queries"
        elif any(w in prompt for w in ["write", "create", "compose", "draft"]):
            category = "creative_writing"
        elif any(w in prompt for w in ["explain", "what is", "how does", "why"]):
            category = "explanations"

        if category not in gaps:
            gaps[category] = {"total_score": 0, "count": 0, "prompts": []}

        gaps[category]["total_score"] += score
        gaps[category]["count"] += 1
        gaps[category]["prompts"].append(result.get("prompt", ""))

    # Convert to EvalGap objects with severity (inverse of avg score)
    eval_gaps = []
    for category, data in gaps.items():
        avg_score = data["total_score"] / max(data["count"], 1)
        severity = max(0.0, min(1.0, 1.0 - (avg_score / 10.0)))
        eval_gaps.append(EvalGap(
            category=category,
            severity=round(severity, 2),
            sample_prompts=data["prompts"][:5],  # Keep up to 5 example prompts
        ))

    return sorted(eval_gaps, key=lambda g: g.severity, reverse=True)


def generate_targeted_data(
    client: LMDataToolsClient,
    gaps: List[EvalGap],
    samples_per_gap: int = 20,
) -> Optional[Path]:
    """Generate targeted training data for the weakest evaluation categories.

    Args:
        client: Configured LMDataToolsClient
        gaps: Eval gap analysis results
        samples_per_gap: Number of samples to generate per gap category

    Returns:
        Path to merged JSONL file, or None if no generation was possible
    """
    if not gaps:
        print("[data-gen] No evaluation gaps detected — data already well-covered")
        return None

    print(f"[data-gen] Found {len(gaps)} gap(s) to address:")
    for gap in gaps[:3]:  # Show top 3
        print(f"  - {gap.category}: severity={gap.severity:.2f}")

    generated_files = []

    for gap in gaps:
        try:
            if gap.category in ("technical_instructions", "explanations"):
                dest = client.generate_instruction_data(
                    instructions_or_prompts=gap.sample_prompts,
                    style="instruction",
                )
            elif gap.category == "creative_writing":
                dest = client.generate_persona_data(
                    persona_description=f"Helpful assistant specializing in {gap.category}",
                    num_samples=samples_per_gap,
                )
            else:
                dest = client.generate_instruction_data(
                    instructions_or_prompts=gap.sample_prompts,
                    style="instruction",
                )
            generated_files.append(dest)
        except Exception as e:
            print(f"[data-gen] Failed to generate data for {gap.category}: {e}")

    if not generated_files:
        return None

    # Merge all generated files into one
    merged = client.config.output_dir / "targeted_data_merged.jsonl"
    with open(merged, "w", encoding="utf-8") as out:
        for fp in generated_files:
            out.write(fp.read_text(encoding="utf-8"))

    print(f"[data-gen] Merged {len(generated_files)} file(s) → {merged}")
    return merged


if __name__ == "__main__":
    # Quick connectivity test
    client = LMDataToolsClient()
    try:
        resp = client._http_get("/api/jobs")
        print(f"LM Data Tools API reachable: {client.config.base_url}")
        print(f"Response: {json.dumps(resp, indent=2)[:200]}...")
    except Exception as e:
        print(f"LM Data Tools API unreachable: {e}")
