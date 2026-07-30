"""Dataset Builder — HF search, gap analysis, LM Data Tools generation, assembly.

Searches HuggingFace Hub for relevant datasets, analyzes coverage gaps against
target capabilities, generates targeted supplemental data via LM Data Tools API,
and assembles everything into a normalized JSONL training dataset ready for fine-tuning.

Usage:
    from auto_sft.dataset_builder import DatasetBuilder, BuilderConfig
    
    result = DatasetBuilder(BuilderConfig(
        task_description="summarize long conversations without losing details",
    )).build()
    
    # result.dataset_path -> path to final assembled JSONL
"""

import os
import sys
import json
import time
import hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

from auto_sft.eval import DEFAULT_JUDGE_MODEL


@dataclass
class BuilderConfig:
    """Configuration for the dataset builder pipeline."""
    task_description: str = ""
    domain_keywords: List[str] = field(default_factory=list)
    
    output_dir: str = "Q:\\datasets\\builder_output"
    
    hf_search_limit: int = 20
    min_dataset_examples: int = 500
    
    data_gen_enabled: bool = True
    data_gen_api_url: str = "http://10.0.0.150:8910"
    max_generated_samples: int = 200

    # Judge model for keyword extraction and gap analysis. Same knob as the
    # search's --eval-model / settings.json "eval_model"; blank is not allowed
    # here, so it falls back to the one shared default.
    eval_model: str = DEFAULT_JUDGE_MODEL


@dataclass
class BuildResult:
    """Results from a dataset build run."""
    dataset_path: str = ""
    hf_datasets_used: List[dict] = field(default_factory=list)
    gaps_identified: List[str] = field(default_factory=list)
    generated_samples: int = 0
    total_examples: int = 0
    stats_file: str = ""


class DatasetBuilder:
    """Full dataset assembly pipeline."""

    def __init__(self, config: BuilderConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Intermediate state
        self.hf_datasets_found: List[dict] = []
        self.gaps_identified: List[str] = []

    def build(self) -> BuildResult:
        """Execute the full dataset assembly pipeline."""
        print("=" * 60)
        print("Dataset Builder")
        print(f"Task: {self.config.task_description}")
        print(f"Output: {self.output_dir}")
        print("=" * 60)

        result = BuildResult()
        
        try:
            # Phase 1: Extract keywords if not provided
            keywords = self._extract_keywords()
            
            # Phase 2: Search HF Hub
            self.hf_datasets_found = self._search_hf_hub(keywords)
            print(f"\n[HF] Found {len(self.hf_datasets_found)} candidate datasets")
            result.hf_datasets_used = self.hf_datasets_found[:5]
            
            # Phase 3: Gap analysis
            if self.config.data_gen_enabled:
                self.gaps_identified = self._analyze_gaps(keywords)
                print(f"\n[Gaps] Identified {len(self.gaps_identified)} capability gaps")
                
                # Save gap analysis
                with open(self.output_dir / "gap_analysis.json", "w") as f:
                    json.dump(self.gaps_identified, f, indent=2)
                    
                # Phase 4: Generate targeted data for each gap
                generated_count = self._generate_gap_data()
                print(f"\n[Gen] Generated {generated_count} samples to fill gaps")
                result.generated_samples = generated_count
                
            else:
                print("\n[Gaps] Gap analysis disabled — using HF datasets only")
                
        except Exception as e:
            import traceback
            print(f"\n[Build Error] {e}")
            traceback.print_exc()
            
        # Phase 5: Assemble final dataset
        result.dataset_path = str(self.output_dir / "dataset.jsonl")
        result.total_examples = self._assemble_dataset(result.dataset_path)
        
        # Fail fast if no usable data was produced
        if result.total_examples == 0:
            error_report = (
                f"\n{'='*60}\n"
                f"DATASET BUILD FAILED — NO TRAINING DATA PRODUCED\n"
                f"{'='*60}\n"
                f"Task: {self.config.task_description}\n"
                f"HF datasets found: {len(self.hf_datasets_found)}\n"
                f"Gaps identified: {len(self.gaps_identified)}\n"
                f"Generated samples: {result.generated_samples}\n"
                f"Final dataset: 0 examples\n"
                f"\n"
                f"Possible causes:\n"
                f"  1. HuggingFace Hub search returned no matching datasets\n"
                f"  2. All HF datasets were below min_dataset_examples ({self.config.min_dataset_examples})\n"
                f"  3. LM Data Tools API ({self.config.data_gen_api_url}) is unreachable or returned no data\n"
                f"  4. Generated data had no valid instruction/output pairs after normalization\n"
                f"\n"
                f"Remediation:\n"
                f"  - Check network connectivity to HuggingFace Hub and LM Data Tools API\n"
                f"  - Try broader domain_keywords or a different task_description\n"
                f"  - Lower min_dataset_examples (currently {self.config.min_dataset_examples})\n"
                f"  - Set data_gen_enabled=False if LM Data Tools is not available\n"
                f"{'='*60}"
            )
            print(error_report)
            raise RuntimeError(error_report)
        
        # Save stats
        stats = {
            "task_description": self.config.task_description,
            "hf_datasets_evaluated": len(self.hf_datasets_found),
            "gaps_identified": len(self.gaps_identified), 
            "generated_samples": result.generated_samples,
            "total_examples": result.total_examples,
            "output_path": result.dataset_path,
        }
        
        stats_file = str(self.output_dir / "build_stats.json")
        with open(stats_file, "w") as f:
            json.dump(stats, f, indent=2)
            
        result.stats_file = stats_file
        
        print(f"\n{'='*60}")
        print(f"Build Complete!")  
        print(f"Dataset: {result.dataset_path} ({result.total_examples} examples)")
        print("=" * 60)
        
        return result

    def _extract_keywords(self) -> List[str]:
        """Extract domain keywords from task description using LLM."""
        if self.config.domain_keywords:
            return self.config.domain_keywords
            
        # Try LLM-based extraction
        try:
            from auto_sft.eval import Evaluator, EvalConfig
            
            api_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            api_key = os.environ.get("OPENAI_API_KEY")
            
            evaluator = Evaluator(EvalConfig(
                base_url=api_base,
                api_key=api_key or "",
                model=self.config.eval_model
            ))
            
            prompt = f"""Extract 3-5 domain keywords from this task description. 
Respond with ONLY a JSON array (no markdown):

Task: "{self.config.task_description}"

Example format: ["keyword1", "keyword2"]"""
            
            response = evaluator.client.chat.completions.create(
                model=evaluator.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1, max_tokens=100
            )
            
            text = response.choices[0].message.content.strip()
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                    
            keywords = json.loads(text)
            print(f"[Keywords] Extracted: {keywords}")
            return keywords
            
        except Exception as e:
            print(f"[Keywords] LLM extraction failed ({e}), using fallback")
            # Fallback: simple keyword splitting  
            words = self.config.task_description.split()[:5]
            return [w.strip(".,!?;:") for w in words if len(w) > 3]

    def _search_hf_hub(self, keywords: List[str]) -> List[dict]:
        """Search HuggingFace Hub for relevant datasets."""
        try:
            from huggingface_hub import HfApi
            
            api = HfApi()
            
            # Try multiple search queries for better coverage
            search_queries = []
            if keywords:
                search_queries.append(" ".join(keywords))
            search_queries.append(self.config.task_description[:50])
            # Add a generic fallback if first queries are too narrow
            if keywords and len(keywords) > 2:
                search_queries.append(" ".join(keywords[:2]))
            
            all_candidates = []
            seen_ids = set()
            
            for query in search_queries:
                if not query.strip():
                    continue
                print(f"[HF] Searching for: '{query}'")
                try:
                    # Note: list_datasets does NOT support `direction` kwarg
                    datasets = list(api.list_datasets(
                        search=query,
                        limit=self.config.hf_search_limit,
                        sort="downloads",
                    ))
                    
                    for ds in datasets:
                        if ds.id in seen_ids:
                            continue
                        seen_ids.add(ds.id)
                        
                        # Get example count from card data (unreliable — often missing)
                        num_examples = None
                        if hasattr(ds, 'cardData') and ds.cardData:
                            if hasattr(ds.cardData, 'dataset_info'):
                                info = ds.cardData.dataset_info
                                num_examples = getattr(info, 'num_examples', None)
                            
                        # Only skip if we KNOW it's too small
                        if num_examples is not None and num_examples < self.config.min_dataset_examples:
                            continue
                            
                        all_candidates.append({
                            "name": ds.id,
                            "description": str(getattr(ds, 'description', ''))[:300],
                            "downloads": getattr(ds, 'downloads', 0),
                            "num_examples": num_examples,
                            "tags": list(getattr(ds.cardData, 'tags', [])) if hasattr(ds, 'cardData') else [],
                        })
                except Exception as e:
                    print(f"[HF] Query '{query}' failed: {e}")
                    continue
                    
            # Sort by downloads (descending) — most popular first
            all_candidates.sort(key=lambda x: x.get("downloads", 0), reverse=True)
            
            # Take top N
            candidates = all_candidates[:self.config.hf_search_limit]
            
            print(f"[HF] {len(candidates)} datasets after filtering ({len(all_candidates)} total before limit)")
            
            # Save candidates for reference
            with open(self.output_dir / "hf_candidates.json", "w") as f:
                json.dump(candidates, f, indent=2)
                
            return candidates
            
        except Exception as e:
            print(f"[HF] Search failed ({e}) — continuing without HF datasets")
            return []

    def _analyze_gaps(self, keywords: List[str]) -> List[str]:
        """Analyze coverage gaps between available data and target capabilities."""
        if not self.hf_datasets_found:
            return [self.config.task_description]  # Everything is a gap if no HF data
            
        corpus = "\n".join([
            f"{ds['name']}: {ds.get('description', '')}" 
            for ds in self.hf_datasets_found
        ])
        
        try:
            from auto_sft.eval import Evaluator, EvalConfig
            
            api_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            api_key = os.environ.get("OPENAI_API_KEY")
            
            evaluator = Evaluator(EvalConfig(
                base_url=api_base,
                api_key=api_key or "",
                model=self.config.eval_model
            ))
            
            prompt = f"""Analyze these datasets against the target task and identify capability gaps:

Target task: "{self.config.task_description}"
Keywords: {', '.join(keywords)}

Available datasets:
{corpus[:1500]}

Respond with ONLY a JSON array of gap descriptions (no markdown):
["gap description 1", "gap description 2"]"""
            
            response = evaluator.client.chat.completions.create(
                model=evaluator.config.model,
                messages=[{"role": "user", "content": prompt}], 
                temperature=0.3, max_tokens=500
            )
            
            text = response.choices[0].message.content.strip()
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                    
            gaps = json.loads(text)
            return gaps
            
        except Exception as e:
            print(f"[Gaps] Analysis failed ({e}) — using task description as gap")
            return [self.config.task_description]

    def _generate_gap_data(self) -> int:
        """Generate targeted data for each identified gap via LM Data Tools API."""
        from auto_sft.data_gen import LMDataToolsClient, DataGenConfig

        # Note: llm_settings must be passed inline in the params dict when calling
        # generate_instruction_data(). The API requires an LLM endpoint configured.
        dg_config = DataGenConfig(base_url=self.config.data_gen_api_url)
        client = LMDataToolsClient(config=dg_config)
        generated_dir = self.output_dir / "generated"
        generated_dir.mkdir(parents=True, exist_ok=True)
        
        total_generated = 0
        
        for i, gap in enumerate(self.gaps_identified):
            print(f"\n[Gen] Generating data for gap {i+1}/{len(self.gaps_identified)}: {gap}")
            
            try:
                # Build generation prompt from gap description
                gen_prompt = (
                    f"Generate high-quality instruction-following training examples.\n"
                    f"Task context: {self.config.task_description}\n"
                    f"Specific capability needed: {gap}\n"
                    f"Format: instruction/output pairs. Each example distinct."
                )
                
                # Use LM Data Tools Datawriter to generate instruction data
                output_path = client.generate_instruction_data(
                    instructions_or_prompts=[gen_prompt[:2000]],
                    style="instruction",
                )
                
                # Copy to generated dir
                gap_file = generated_dir / f"gap_{i+1:02d}.jsonl"
                import shutil
                shutil.copy2(str(output_path), str(gap_file))
                
                # Count lines
                line_count = sum(1 for _ in open(gap_file))
                total_generated += line_count
                print(f"[Gen] Saved {line_count} samples → {gap_file}")
                    
            except Exception as e:
                print(f"[Gen] Gap generation failed ({e}) — skipping")
                
        return total_generated

    def _assemble_dataset(self, output_path: str) -> int:
        """Assemble all data sources into a single normalized JSONL file."""
        seen_hashes = set()
        assembled_count = 0
        
        with open(output_path, "w", encoding="utf-8") as out_f:
            # First: download and merge HF datasets
            if self.hf_datasets_found:
                print(f"\n[Assembly] Downloading HF datasets...")
                for ds_info in self.hf_datasets_found[:5]:  # Top 5
                    count = self._download_and_merge_hf(ds_info["name"], out_f, seen_hashes)
                    assembled_count += count
                    if assembled_count >= 2000:  # Cap total for sub-1B models
                        print(f"[Assembly] Reached 2000 example cap — stopping HF download")
                        break
                        
            # Second: merge generated data (targeted gap-fill, highest priority)
            generated_dir = self.output_dir / "generated"
            if generated_dir.exists():
                for gap_file in sorted(generated_dir.glob("gap_*.jsonl")):
                    count = self._merge_jsonl(gap_file, out_f, seen_hashes)
                    assembled_count += count
                    
        print(f"[Assembly] Final dataset: {assembled_count} unique examples")
        
        return assembled_count

    def _download_and_merge_hf(self, dataset_name: str, out_f, seen_hashes: set) -> int:
        """Download a HF dataset, normalize, and merge into output."""
        try:
            from datasets import load_dataset
            
            print(f"  Downloading {dataset_name}...")
            ds = load_dataset(dataset_name, split="train", streaming=True)
            
            count = 0
            for row in ds:
                if count >= 1000:  # Cap per dataset
                    break
                    
                # Try common field name patterns
                instruction = (
                    row.get("instruction", "") or row.get("question", "") or 
                    row.get("prompt", "") or row.get("input", "") or
                    row.get("text", "") or row.get("document", "") or
                    row.get("source", "") or ""
                )
                output = (
                    row.get("output", "") or row.get("answer", "") or
                    row.get("response", "") or row.get("summary", "") or
                    row.get("target", "") or row.get("highlights", "") or ""
                )
                input_text = row.get("context", "") or row.get("input", "") or ""
                
                # Skip empty rows
                if not instruction or not output:
                    continue
                    
                # Deduplicate by instruction hash
                content_hash = hashlib.md5(instruction.lower().strip().encode()).hexdigest()[:8]
                if content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)
                
                normalized = {
                    "instruction": instruction.strip()[:2000],  # Cap very long fields
                    "output": output.strip()[:1000],
                }
                if input_text and input_text.strip() != instruction.strip():
                    normalized["input"] = input_text.strip()[:1000]
                    
                out_f.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                count += 1
                
            print(f"  → {count} examples from {dataset_name}")
            return count
            
        except Exception as e:
            print(f"  → Failed to download {dataset_name}: {e}")
            return 0

    def _merge_jsonl(self, source_path: Path, out_f, seen_hashes: set) -> int:
        """Merge a JSONL file into output, deduplicating by instruction hash."""
        count = 0
        
        try:
            with open(source_path, "r", encoding="utf-8") as src_f:
                for line in src_f:
                    line = line.strip()
                    if not line:
                        continue
                        
                    try:
                        sample = json.loads(line)
                        
                        # Normalize to standard format  
                        instruction = sample.get("instruction", "") or sample.get("question", "")
                        output = sample.get("output", "") or sample.get("answer", "")
                        input_text = sample.get("input", "") or sample.get("context", "")
                        
                        if not instruction or not output:
                            continue
                            
                        # Deduplicate by instruction hash
                        content_hash = hashlib.md5(instruction.lower().strip().encode()).hexdigest()[:8]
                        if content_hash in seen_hashes:
                            continue
                            
                        seen_hashes.add(content_hash)
                        
                        normalized = {
                            "instruction": instruction.strip(),
                            "output": output.strip(),
                        }
                        if input_text:
                            normalized["input"] = input_text.strip()
                            
                        out_f.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                        count += 1
                        
                    except json.JSONDecodeError:
                        continue
                        
        except FileNotFoundError:
            pass
            
        return count


def main():
    """CLI entry point for dataset builder."""
    import argparse
    
    parser = argparse.ArgumentParser(description="AutoSFT Dataset Builder")  
    parser.add_argument("task", help="Task description for the dataset")
    parser.add_argument("--keywords", default="", 
                       help="Comma-separated domain keywords (auto-extracted if empty)")
    parser.add_argument("--output-dir", default="Q:\\datasets\\builder_output",
                       help="Output directory for assembled dataset")
    parser.add_argument("--no-gen", action="store_true",
                       help="Disable LM Data Tools generation step")
    parser.add_argument("--hf-limit", type=int, default=20,
                       help="Number of HF datasets to evaluate")
                       
    args = parser.parse_args()
    
    config = BuilderConfig(
        task_description=args.task,
        domain_keywords=[k.strip() for k in args.keywords.split(",")] if args.keywords else [],
        output_dir=args.output_dir,
        data_gen_enabled=not args.no_gen,
        hf_search_limit=args.hf_limit,
    )
    
    result = DatasetBuilder(config).build()
    
    # Exit code based on success
    sys.exit(0 if result.total_examples > 0 else 1)


if __name__ == "__main__":
    main()