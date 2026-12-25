import json
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ast_pipeline import ASTPreprocessor, ASTResult, rehydrate_lines, rehydrate_text

SYSTEM_PROMPT = (
    "You are PEFT-Sec, a code security analyzer. Given an AST summary and "
    "line-numbered sanitized source code, detect whether a security vulnerability "
    "exists and respond ONLY with valid JSON containing keys: "
    "is_vulnerable (bool), cwe_id (string), severity (CRITICAL|HIGH|MEDIUM|LOW|UNKNOWN|NONE), "
    "vulnerable_lines (list of ints), and root_cause (concise 1-2 sentence explanation)."
)

SeverityLevel = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN", "NONE"]
CWE_PATTERN = re.compile(r"^CWE-\d+$")
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class VulnPrediction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    is_vulnerable: bool
    cwe_id: str = "NONE"
    severity: SeverityLevel = "NONE"
    vulnerable_lines: List[int] = Field(default_factory=list)
    root_cause: str = ""

    @field_validator("cwe_id", mode="before")
    @classmethod
    def normalize_cwe(cls, v: Any) -> str:
        s = str(v or "NONE").strip().upper()
        if s in ("", "NONE", "N/A", "NULL"):
            return "NONE"
        if s == "CWE-UNKNOWN" or CWE_PATTERN.match(s):
            return s
        m = re.search(r"CWE-\d+", s)
        return m.group(0) if m else "CWE-UNKNOWN"

    @field_validator("severity", mode="before")
    @classmethod
    def normalize_severity(cls, v: Any) -> str:
        s = str(v or "UNKNOWN").strip().upper()
        allowed = {"CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN", "NONE"}
        return s if s in allowed else "UNKNOWN"


def number_lines(sanitized_code: str) -> str:
    return "\n".join(
        f"{idx}: {line}" for idx, line in enumerate(sanitized_code.splitlines(), start=1)
    )


def extract_json_candidate(raw_text: str) -> Tuple[str, bool]:
    """Return (json_string, was_strict_raw_json)."""
    text = (raw_text or "").strip()
    if text.startswith("{") and text.endswith("}"):
        return text, True
    m = JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip(), False
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip(), False
    return text, False


class HFQLoRABackend:
    """4-bit NF4 Qwen2.5-Coder-1.5B + PEFT LoRA adapter inference backend."""

    def __init__(
        self,
        adapter_dir: str,
        base_model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        max_input_tokens: int = 1280,
        max_new_tokens: int = 220,
    ):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens

        major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
        compute_dtype = torch.bfloat16 if major >= 8 else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            device_map={"": 0} if torch.cuda.is_available() else "cpu",
            attn_implementation="sdpa",
        )
        self.model = PeftModel.from_pretrained(base_model, adapter_dir)
        self.model.eval()
        self.model.config.use_cache = True

    def __call__(self, messages: List[Dict[str, str]]) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        ).to(self.model.device)

        with self.torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()


class AgentOrchestrator:
    def __init__(
        self,
        generate_fn: Callable[[List[Dict[str, str]]], str],
        max_retries: int = 2,
    ):
        self.generate_fn = generate_fn
        self.max_retries = max_retries
        self.preprocessor = ASTPreprocessor()

    def _build_initial_messages(self, ast_res: ASTResult) -> List[Dict[str, str]]:
        user_prompt = (
            f"{ast_res.ast_summary}\n"
            f"```{ast_res.effective_language}\n"
            f"{number_lines(ast_res.sanitized_code)}\n"
            f"```"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    @staticmethod
    def _validate_prediction(
        raw_output: str, max_line: int
    ) -> Tuple[Optional[VulnPrediction], List[str], bool]:
        json_str, is_strict_raw = extract_json_candidate(raw_output)
        errors: List[str] = []

        try:
            pred = VulnPrediction.model_validate_json(json_str)
        except ValidationError as exc:
            first_err = exc.errors()[0]
            return None, [f"JSON schema error at {first_err.get('loc')}: {first_err.get('msg')}"], False

        out_of_bounds = [ln for ln in pred.vulnerable_lines if ln < 1 or ln > max_line]
        if out_of_bounds:
            errors.append(
                f"vulnerable_lines {out_of_bounds} exceed valid line range [1, {max_line}]"
            )

        if not pred.is_vulnerable and (pred.vulnerable_lines or pred.cwe_id != "NONE"):
            errors.append(
                "is_vulnerable is false, so cwe_id must be 'NONE' and vulnerable_lines must be []"
            )

        return pred, errors, is_strict_raw

    @staticmethod
    def _repair_prediction(pred: Optional[VulnPrediction], max_line: int) -> VulnPrediction:
        if pred is None:
            return VulnPrediction(
                is_vulnerable=False,
                cwe_id="NONE",
                severity="NONE",
                vulnerable_lines=[],
                root_cause="Fallback: model failed to produce valid JSON after retries.",
            )
        if not pred.is_vulnerable:
            return VulnPrediction(
                is_vulnerable=False,
                cwe_id="NONE",
                severity="NONE",
                vulnerable_lines=[],
                root_cause=pred.root_cause or "No security vulnerability detected.",
            )
        clamped_lines = sorted({ln for ln in pred.vulnerable_lines if 1 <= ln <= max_line})
        return VulnPrediction(
            is_vulnerable=True,
            cwe_id="CWE-UNKNOWN" if pred.cwe_id == "NONE" else pred.cwe_id,
            severity="UNKNOWN" if pred.severity == "NONE" else pred.severity,
            vulnerable_lines=clamped_lines,
            root_cause=pred.root_cause or "Security vulnerability detected.",
        )

    def scan(self, code: str, language: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ast_res = self.preprocessor.process(code, language)
        sanitized_lines = ast_res.sanitized_code.splitlines() if ast_res.sanitized_code else []
        max_line = len(sanitized_lines)

        if max_line == 0:
            return {
                "is_vulnerable": False,
                "cwe_id": "NONE",
                "severity": "NONE",
                "vulnerable_lines": [],
                "sanitized_vulnerable_lines": [],
                "root_cause": "No executable code detected after comment stripping.",
                "effective_language": ast_res.effective_language,
                "ast_summary": ast_res.ast_summary,
                "sinks_found": ast_res.sinks_found,
                "parse_error": ast_res.parse_error,
                "symbol_map": ast_res.symbol_map,
                "verification": {
                    "status": "skipped_empty",
                    "retries_used": 0,
                    "strict_raw_json": True,
                    "errors": [],
                },
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        messages = self._build_initial_messages(ast_res)
        last_pred: Optional[VulnPrediction] = None
        last_errors: List[str] = []
        strict_raw = False
        status = "verified"
        retries_used = 0

        for attempt in range(self.max_retries + 1):
            raw_out = self.generate_fn(messages)
            pred, errors, strict_raw = self._validate_prediction(raw_out, max_line)
            last_pred, last_errors = pred, errors

            if pred is not None and not errors:
                retries_used = attempt
                status = "verified" if attempt == 0 else "verified_after_retry"
                break

            if attempt < self.max_retries:
                retries_used = attempt + 1
                feedback = "; ".join(errors)
                messages = messages + [
                    {"role": "assistant", "content": raw_out},
                    {
                        "role": "user",
                        "content": (
                            f"Validation failed: {feedback}. "
                            f"Respond ONLY with valid JSON matching the schema and ensure "
                            f"every line number is between 1 and {max_line}."
                        ),
                    },
                ]
            else:
                last_pred = self._repair_prediction(pred, max_line)
                status = "repaired" if pred is not None else "fallback_failed"

        final_pred = last_pred
        orig_lines = rehydrate_lines(final_pred.vulnerable_lines, ast_res.line_map)
        rehydrated_cause = rehydrate_text(final_pred.root_cause, ast_res.symbol_map)

        rehydrated_sinks = []
        for s in ast_res.sinks_found:
            m = re.match(r"^(.+)@L(\d+)$", s)
            if m:
                orig_ln = ast_res.line_map.get(int(m.group(2)), int(m.group(2)))
                rehydrated_sinks.append(f"{m.group(1)}@L{orig_ln}")
            else:
                rehydrated_sinks.append(s)

        return {
            "is_vulnerable": final_pred.is_vulnerable,
            "cwe_id": final_pred.cwe_id,
            "severity": final_pred.severity,
            "vulnerable_lines": orig_lines,
            "sanitized_vulnerable_lines": final_pred.vulnerable_lines,
            "root_cause": rehydrated_cause,
            "effective_language": ast_res.effective_language,
            "ast_summary": ast_res.ast_summary,
            "sinks_found": rehydrated_sinks,
            "parse_error": ast_res.parse_error,
            "symbol_map": ast_res.symbol_map,
            "verification": {
                "status": status,
                "retries_used": retries_used,
                "strict_raw_json": strict_raw,
                "errors": last_errors,
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
