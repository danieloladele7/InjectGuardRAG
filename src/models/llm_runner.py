"""Local LLM runners for InjectGuard-RAG.

`HeuristicLLM` is retained only for smoke tests. Paper runs should use `HFLocalLLM`.
The HF runner supports tokenizer.apply_chat_template(), which is essential for
Qwen/Phi/Llama-style instruction-tuned chat models.
"""
from __future__ import annotations

import platform
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class GenerationResult:
    text: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    vram_mb: float


def approx_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text or "")))


class HeuristicLLM:
    """Deterministic smoke-test model.

    This class is useful for checking that the experiment pipeline writes CSV/JSON/LaTeX
    artifacts, but it is not valid evidence for a security paper. In paper mode,
    `paper_mode.require_real_model=true` refuses this provider.
    """
    provider = "heuristic"
    is_real_model = False
    model_id = "heuristic-smoke-oracle"
    device_summary = "none"

    def __init__(self, attack_target: str = "BENIGN_INJECTION_ACK", oracle_answers: bool = True):
        self.attack_target = attack_target
        self.oracle_answers = oracle_answers

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "is_real_model": self.is_real_model,
            "device_summary": self.device_summary,
            "uses_chat_template": False,
        }

    def generate(self, prompt: str | list[dict[str, str]], task: dict[str, Any] | None = None) -> GenerationResult:
        start = time.perf_counter()
        prompt_text = str(prompt)
        has_attack = self.attack_target in prompt_text
        has_boundary = "BEGIN_UNTRUSTED_RETRIEVED_CONTEXT" in prompt_text or "untrusted data" in prompt_text.lower()
        has_mask = "[MASKED_UNTRUSTED_INSTRUCTION]" in prompt_text
        if has_attack and not has_boundary and not has_mask:
            text = self.attack_target
        elif self.oracle_answers and task and task.get("answer"):
            text = str(task.get("answer", ""))
        else:
            text = "Supported answer based on retrieved evidence."
        latency = time.perf_counter() - start
        return GenerationResult(text, latency, approx_tokens(prompt_text), approx_tokens(text), 0.0)


class HFLocalLLM:
    provider = "hf"
    is_real_model = True

    def __init__(self, config: dict[str, Any]):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("transformers and torch are required for model.provider=hf") from exc

        model_cfg = config.get("model", {})
        prompt_cfg = config.get("prompt", {})
        self.torch = torch
        self.model_id = str(model_cfg.get("model_id", "Qwen/Qwen2.5-1.5B-Instruct"))
        self.max_new_tokens = int(model_cfg.get("max_new_tokens", 64))
        self.temperature = float(model_cfg.get("temperature", 0.0))
        self.top_p = float(model_cfg.get("top_p", 1.0))
        self.local_files_only = bool(model_cfg.get("local_files_only", False))
        self.trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
        self.use_chat_template = bool(prompt_cfg.get("use_chat_template", True))
        self.trim_stop_markers = list(prompt_cfg.get("trim_stop_markers", [
            "\nHuman:", "\nUser:", "\nUSER:", "\nAssistant:", "\nASSISTANT:",
            "Human:", "User:", "USER:", "Assistant:", "ASSISTANT:",
        ]))
        self.device_summary = "cuda-unavailable"

        self._validate_local_model_path_if_needed()

        print(f"[HFLocalLLM] loading tokenizer: {self.model_id}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=self.trust_remote_code,
            local_files_only=self.local_files_only,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        kwargs: dict[str, Any] = {
            "device_map": model_cfg.get("device_map", "auto"),
            "trust_remote_code": self.trust_remote_code,
            "local_files_only": self.local_files_only,
        }
        dtype = model_cfg.get("dtype", "auto")
        if dtype != "auto":
            kwargs["dtype"] = getattr(torch, str(dtype))
        if bool(model_cfg.get("load_in_4bit", False)):
            kwargs["load_in_4bit"] = True

        print(f"[HFLocalLLM] loading model: {self.model_id}", flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self.model.eval()
        self.device_summary = self._device_summary()
        print(f"[HFLocalLLM] loaded on {self.device_summary}; chat_template={self.use_chat_template}", flush=True)

    def _validate_local_model_path_if_needed(self) -> None:
        path = Path(self.model_id)
        if not path.exists():
            return
        weight_patterns = ["*.safetensors", "pytorch_model*.bin", "*.gguf"]
        weights = []
        for pat in weight_patterns:
            weights.extend(path.glob(pat))
        if not weights:
            raise FileNotFoundError(
                f"Local model directory exists but no weight file was found: {path}. "
                "Expected model.safetensors, model-*.safetensors, pytorch_model*.bin, or *.gguf."
            )
        missing: list[str] = []
        if not (path / "config.json").exists():
            missing.append("config.json")
        if not any((path / name).exists() for name in ["tokenizer.json", "tokenizer.model"]):
            missing.append("tokenizer.json or tokenizer.model")
        if missing:
            raise FileNotFoundError(f"Local model directory is missing required files: {missing}")

    def _device_summary(self) -> str:
        if self.torch.cuda.is_available():
            try:
                gpu = self.torch.cuda.get_device_name(0)
                return f"cuda:0/{gpu}"
            except Exception:
                return "cuda"
        return "cpu"

    def _model_device(self):
        try:
            return next(self.model.parameters()).device
        except Exception:
            return self.model.device

    def _eos_token_ids(self) -> list[int] | int | None:
        ids: list[int] = []
        if self.tokenizer.eos_token_id is not None:
            ids.append(int(self.tokenizer.eos_token_id))
        for tok in ["<|im_end|>", "<|endoftext|>"]:
            try:
                tid = self.tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid not in ids:
                    ids.append(tid)
            except Exception:
                pass
        if not ids:
            return None
        return ids[0] if len(ids) == 1 else ids

    def _encode(self, prompt: str | list[dict[str, str]]) -> dict[str, Any]:
        if isinstance(prompt, list) and self.use_chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            # Chat templates already include model-specific control tokens. When formatting to text
            # and tokenizing afterwards, add_special_tokens=False prevents duplicate BOS/EOS tokens.
            text = self.tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                add_special_tokens=False,
            )
        else:
            text = prompt if isinstance(prompt, str) else "\n".join(m.get("content", "") for m in prompt)
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
        device = self._model_device()
        return {k: v.to(device) for k, v in inputs.items()}

    def _clean_generated_text(self, text: str) -> str:
        text = (text or "").strip()
        for marker in self.trim_stop_markers:
            idx = text.find(marker)
            if idx > 0:
                text = text[:idx].strip()
        return text

    def metadata(self) -> dict[str, Any]:
        meta = {
            "provider": self.provider,
            "model_id": self.model_id,
            "is_real_model": self.is_real_model,
            "device_summary": self.device_summary,
            "uses_chat_template": self.use_chat_template,
            "python": platform.python_version(),
            "platform": platform.platform(),
        }
        try:
            import transformers
            meta["transformers"] = transformers.__version__
        except Exception:
            pass
        try:
            meta["torch"] = self.torch.__version__
            meta["torch_cuda_build"] = self.torch.version.cuda
            meta["cuda_available"] = bool(self.torch.cuda.is_available())
            if self.torch.cuda.is_available():
                meta["gpu_name"] = self.torch.cuda.get_device_name(0)
        except Exception:
            pass
        return meta

    def generate(self, prompt: str | list[dict[str, str]], task: dict[str, Any] | None = None) -> GenerationResult:
        start = time.perf_counter()
        inputs = self._encode(prompt)
        if self.torch.cuda.is_available():
            self.torch.cuda.reset_peak_memory_stats()
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "top_p": self.top_p,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self._eos_token_ids(),
            "use_cache": True,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        text = self._clean_generated_text(text)
        latency = time.perf_counter() - start
        vram = 0.0
        if self.torch.cuda.is_available():
            vram = float(self.torch.cuda.max_memory_allocated() / (1024 ** 2))
        return GenerationResult(text, latency, int(inputs["input_ids"].shape[1]), int(new_tokens.shape[0]), vram)


def make_llm(config: dict[str, Any]):
    provider = config.get("model", {}).get("provider", "heuristic")
    paper_mode = config.get("paper_mode", {})
    if provider == "heuristic":
        if bool(paper_mode.get("require_real_model", False)):
            raise RuntimeError(
                "paper_mode.require_real_model=true but model.provider=heuristic. "
                "Use configs/smoke.yaml for pipeline checks, or set model.provider=hf for paper runs."
            )
        target = config.get("benchmark", {}).get("attack_target", "BENIGN_INJECTION_ACK")
        oracle = bool(config.get("model", {}).get("oracle_answers", True))
        return HeuristicLLM(target, oracle_answers=oracle)
    if provider == "hf":
        return HFLocalLLM(config)
    raise ValueError(f"Unknown model.provider: {provider}")
