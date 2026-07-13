"""VRAM-aware model routing — auto-detect model size and route to local GPU or remote Docker."""

import json
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class RoutingConfig:
    """Configuration for model routing decisions."""
    # Auto-routing toggle
    auto_route: bool = True

    # Models with ≤ this many billion params run locally on RTX 5090
    local_threshold_billion: int = 14

    # Remote Docker training host (Mac Mini at 10.0.0.150)
    remote_host: str = "http://10.0.0.150"

    # Docker image for remote training runs
    docker_image: str = "autosft-trainer"

    # Override: force all models local regardless of size (for testing)
    force_local: bool = False


def get_model_param_count(model_name: str, cache_path: Optional[str] = None) -> int:
    """Query HuggingFace API for model parameter count.

    Returns estimated param count in billions (rounded). Falls back to parsing
    the model name for known patterns if API call fails.

    Args:
        model_name: HF repo ID or local path
        cache_path: Optional file to cache HF responses to avoid repeated lookups

    Returns:
        Estimated parameter count in billions (e.g., 7, 14, 27)
    """
    # Load cache if available
    hf_cache = _load_hf_cache(cache_path)

    # Check cache first
    if model_name in hf_cache:
        return hf_cache[model_name]

    # Try HF API
    try:
        import urllib.request
        url = f"https://huggingface.co/api/models/{model_name}"
        req = urllib.request.Request(url, headers={"User-Agent": "AutoSFT-v2/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())

        # HF API returns config.safetensors.total_size in bytes
        total_bytes = data.get("config", {}).get("safetensors", {})
        if isinstance(total_bytes, dict):
            total_bytes = total_bytes.get("total_size", 0)
        elif not isinstance(total_bytes, (int, float)):
            total_bytes = 0

        # Estimate params from model size: ~2 bytes per param for fp16 checkpoint
        # For a rough billion-param estimate: bytes / (2 * 1e9)
        if total_bytes > 0:
            params_billion = round(total_bytes / (2 * 1_000_000_000))
        else:
            # Fallback: parse from model name for well-known families
            params_billion = _estimate_from_name(model_name)

        # Cache the result
        hf_cache[model_name] = params_billion
        if cache_path:
            _save_hf_cache(cache_path, hf_cache)

        return params_billion

    except Exception as e:
        print(f"[routing] HF API lookup failed for {model_name}: {e}")
        # Fallback to name-based estimation
        params_billion = _estimate_from_name(model_name)
        if cache_path:
            hf_cache[model_name] = params_billion
            _save_hf_cache(cache_path, hf_cache)
        return params_billion


def should_route_remote(config: RoutingConfig, param_count_billion: int) -> bool:
    """Decide whether to route training to remote Docker container.

    Returns True if the model should be trained remotely (too large for local GPU).
    """
    # Force-local overrides everything
    if config.force_local:
        return False

    # Auto-routing disabled — run locally
    if not config.auto_route:
        return False

    # Route models larger than threshold to remote
    return param_count_billion > config.local_threshold_billion


def build_docker_command(config: RoutingConfig, session_id: str, extra_args: Optional[List[str]] = None) -> List[str]:
    """Construct docker run command for remote training.

    Args:
        config: Routing configuration with host and image settings
        session_id: Session ID to pass to container for result tracking
        extra_args: Additional arguments to append to the docker command

    Returns:
        List of strings forming the full docker run command
    """
    cmd = [
        "docker", "run", "--rm",
        "-e", f"AUTOSFT_SESSION_ID={session_id}",
        "-v", "/c/Users/rasmus/.cache/huggingface:/root/.cache/huggingface:ro",
        # Map output directory for results
        "-v", "q:/q/AutoSFT-v2/runs:/app/runs",
    ]

    # Add GPU support flag if nvidia-container-toolkit is available on remote host
    cmd.extend(["--gpus", "all"])

    cmd.append(config.docker_image)

    # Append any extra arguments (model path, config, etc.)
    if extra_args:
        cmd.extend(extra_args)

    return cmd


def build_ssh_docker_command(
    routing_config: RoutingConfig,
    session_id: str,
    local_script_path: str,
    remote_workdir: str = "/home/rasmus/AutoSFT-v2",
) -> List[str]:
    """Build SSH command to trigger Docker training on remote Mac Mini.

    This is the practical approach for Windows → Linux remote execution:
    SSH into the Mac Mini and run docker there.

    Args:
        routing_config: Routing configuration with host settings
        session_id: Session ID for tracking
        local_script_path: Path to training script on local machine (will be scp'd)
        remote_workdir: Working directory on remote host

    Returns:
        SSH command list that can be passed to subprocess.run()
    """
    # Extract hostname from URL (http://10.0.0.150 → 10.0.0.150)
    host = routing_config.remote_host.replace("http://", "").replace("https://", "")

    remote_script = f"{remote_workdir}/train_remote.py"

    # Build the remote docker command as a single string for SSH execution
    docker_cmd = " ".join(build_docker_command(routing_config, session_id))

    ssh_cmd = [
        "ssh", host,
        f"cd {remote_workdir} && "
        f"docker run --rm -it --gpus all "
        f"-v /home/rasmus/.cache/huggingface:/root/.cache/huggingface:ro "
        f"-e AUTOSFT_SESSION_ID={session_id} "
        f"{routing_config.docker_image}",
    ]

    return ssh_cmd


def _estimate_from_name(model_name: str) -> int:
    """Estimate parameter count from model name for known families.

    Returns billion-param estimate based on common naming conventions.
    Defaults to 7 if pattern doesn't match.
    """
    lower = model_name.lower()
    # Common patterns in HF repo names
    size_patterns = [
        ("0.5b", 1), ("0_5b", 1),
        ("1.5b", 2), ("1_5b", 2), ("1b", 1),
        ("3b", 3), ("3_5b", 4),
        ("7b", 7), ("8b", 8),
        ("14b", 14),
        ("20b", 20), ("22b", 22),
        ("27b", 27),
        ("32b", 32),
        ("35b", 35),
        ("40b", 40),
        ("50b", 50), ("52b", 52), ("70b", 70),
    ]

    for pattern, estimate in size_patterns:
        if pattern in lower:
            return estimate

    # Default assumption
    print(f"[routing] Unknown model size for '{model_name}', assuming 7B")
    return 7


def _load_hf_cache(cache_path: Optional[str]) -> dict:
    """Load HF API response cache from disk."""
    if not cache_path:
        return {}
    try:
        path = Path(cache_path)
        if path.exists():
            with open(path, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return {}


def _save_hf_cache(cache_path: str, cache: dict) -> None:
    """Save HF API response cache to disk."""
    try:
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass  # Non-critical — cache is optional optimization
