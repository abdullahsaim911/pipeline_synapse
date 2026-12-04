"""
VLM Snapshot Engine (M2)

Universal Eye" for pipeline - analyzes complete video frames from STEM lectures.
Uses the configured Qwen3-VL remote provider or legacy local backends.
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, Optional

from category_normalization import normalize_category_labels, prompt_category_for
from modal_inference.config import (
    DEFAULT_STRUCTURED_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
)
from visual_evidence import (
    COMPACT_OBSERVATION_SCHEMA,
    adapt_legacy_snapshot,
    assemble_compact_qwen_observation,
    normalize_compact_relations,
)
from visual_evidence.models import ValidationDiagnostic, VisualEvidence
from stage_tracing import trace_stage
from vlm_engine import prompts

# Lightweight provider constants and response types (no PyTorch/Transformers eager load)
from vlm_interface import (
    PROVIDER_ENV_VAR,
    PROVIDER_LOCAL,
    PROVIDER_MODAL,
    VALID_PROVIDERS,
    VLMResponse,
    VLMInterfaceError,
    VLMAuthenticationError,
    VLMContextBudgetError,
    VLMTimeoutError,
    VLMRemoteError,
)


logger = logging.getLogger(__name__)


def print(*values, **_kwargs):  # noqa: A001
    """Keep legacy VLM diagnostics available only at DEBUG level."""
    logger.debug(" ".join(str(value) for value in values))


class SnapshotEngine:
    """
    VLM Engine for analyzing STEM lecture frames.

    Reuses the selected provider for structured single-frame observations.
    """

    # Prompt text lives in vlm_engine/prompts.py.
    SYSTEM_PROMPT = prompts.SYSTEM_PROMPT
    CATEGORY_DISCOVERY = prompts.CATEGORY_DISCOVERY
    CANONICAL_CATEGORY_DIRECTIVES = prompts.CANONICAL_CATEGORY_DIRECTIVES
    CATEGORY_DIRECTIVES = prompts.CATEGORY_DIRECTIVES

    def _create_failed_snapshot(self, error_msg: str, primary_type: str = "unknown") -> Dict:
        """
        Return a normalized failure snapshot dictionary.

        Guarantees all required fields are present with correct types so that
        downstream consumers (synthesizer, QA, orchestrator) can detect the failure
        reliably without crashing or generating hallucinated visual evidence.
        """
        clean_type = primary_type if primary_type else "unknown"
        snapshot = {
            "_error": True,
            "_error_detail": str(error_msg),
            "content_type": clean_type,
            "detected_types": [clean_type],
            "visual_analysis": {},
            "structural_description": "",
            "reading_order": [],
            "conceptual_hints": "",
            "layout": "",
            "text_readout": "",
            "spatial_map": "",
            "colors_styles": "",
            "missing_elements": f"VLM analysis failed: {error_msg}",
        }
        snapshot["visual_evidence"] = adapt_legacy_snapshot(snapshot).to_schema_dict()
        return snapshot

    def __init__(
        self,
        model_path: str = "f:\\Prototyping\\Synapse\\models\\Qwen2-VL-7B-Instruct-GGUF",
        device_map: str = "auto",
        use_4bit: bool = True,
        use_flash_attention: bool = False,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        use_gguf: bool = True,
        n_gpu_layers: int = 24,
        n_ctx: int = 4096,
        n_threads: int = 6,
        provider: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ):
        """
        Initialize VLM Engine.

        Supports:
        - Remote Modal VLM backend (provider="modal")
        - Local GGUF / Transformers backend (provider="local")
        """
        if provider is None:
            provider = os.environ.get(PROVIDER_ENV_VAR, PROVIDER_MODAL).strip().lower()
        else:
            provider = provider.strip().lower()

        if provider not in VALID_PROVIDERS:
            raise ValueError(
                f"Unsupported VLM provider '{provider}'. Must be one of: {sorted(VALID_PROVIDERS)}"
            )

        self.provider = provider

        if self.provider == PROVIDER_MODAL:
            from vlm_interface.modal_vlm_interface import ModalVLMInterface
            print("[Snapshot Engine] Initializing remote Modal VLM backend...")
            configured_tokens = max_tokens
            if configured_tokens is None:
                configured_tokens = int(
                    os.environ.get(
                        "SYNAPSE_VLM_STRUCTURED_MAX_TOKENS",
                        os.environ.get(
                            "SYNAPSE_MODAL_MAX_TOKENS",
                            str(DEFAULT_STRUCTURED_MAX_TOKENS),
                        ),
                    )
                )
            if not 1 <= configured_tokens <= MAX_OUTPUT_TOKENS:
                raise ValueError(
                    "Structured VLM output token limit must be between 1 and "
                    f"{MAX_OUTPUT_TOKENS}; received {configured_tokens}."
                )
            self.structured_max_tokens = configured_tokens
            self.vlm_interface = ModalVLMInterface(
                endpoint_url=endpoint_url,
                api_key=api_key,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                max_tokens=self.structured_max_tokens,
            )
            self.model_name = self.vlm_interface.model_name
            self.model_path = "modal"
            self.use_gguf = False
            print(f"[Snapshot Engine] VLM Engine initialized (Modal: {self.model_name})")
            return

        # Local provider initialization (lazy imports)
        print("[Snapshot Engine] Initializing local VLM backend...")
        try:
            from .gguf_vlm_engine import GGUFVLMEngine, GGUFVLMDetectionError
            gguf_available = True
        except ImportError:
            gguf_available = False
            GGUFVLMEngine = None
            GGUFVLMDetectionError = Exception

        self.model_name = model_path
        self.model_path = model_path
        self.use_gguf = use_gguf

        # Try GGUF backend first if enabled
        if use_gguf and gguf_available:
            try:
                gguf_model_path = os.path.join(model_path, "Qwen2-VL-7B-Instruct-Q4_K_M.gguf")
                mmproj_path = os.path.join(model_path, "mmproj-Qwen2-VL-7B-Instruct-f16.gguf")

                if os.path.exists(gguf_model_path) and os.path.exists(mmproj_path):
                    print("[Snapshot Engine] Using GGUF backend")
                    self.vlm_interface = GGUFVLMEngine(
                        model_path=gguf_model_path,
                        mmproj_path=mmproj_path,
                        n_gpu_layers=n_gpu_layers,
                        n_ctx=n_ctx,
                        n_threads=n_threads
                    )
                    print("[Snapshot Engine] VLM Engine initialized (GGUF)")
                    return
                else:
                    print("[Snapshot Engine] GGUF files not found, falling back to transformers")
                    raise FileNotFoundError("GGUF files not found")
            except Exception as e:
                print(f"[Snapshot Engine] 7B GGUF initialization failed: {e}")
                print("[Snapshot Engine] Falling back to 2B GGUF backend")

                fallback_dir = os.path.normpath(os.path.join(
                    os.path.dirname(model_path), "Qwen2-VL-2B-Instruct-GGUF"
                ))
                fallback_model = os.path.join(fallback_dir, "Qwen2-VL-2B-Instruct-Q4_K_M.gguf")
                fallback_mmproj = os.path.join(fallback_dir, "mmproj-Qwen2-VL-2B-Instruct-f16.gguf")

                try:
                    if os.path.exists(fallback_model) and os.path.exists(fallback_mmproj):
                        self.vlm_interface = GGUFVLMEngine(
                            model_path=fallback_model,
                            mmproj_path=fallback_mmproj,
                            n_gpu_layers=n_gpu_layers,
                            n_ctx=n_ctx,
                            n_threads=n_threads
                        )
                        self.model_name = fallback_dir
                        print("[Snapshot Engine] VLM Engine initialized (2B GGUF fallback)")
                        return
                    else:
                        print(f"[Snapshot Engine] 2B GGUF files not found at {fallback_dir}")
                except Exception as fallback_e:
                    print(f"[Snapshot Engine] 2B GGUF fallback also failed: {fallback_e}")

                raise RuntimeError("Both 7B and 2B GGUF backends failed to initialize")

        # Transformers backend fallback for local provider
        from vlm_interface import Qwen2VLInterface
        print(f"[Snapshot Engine] 4-bit quantization: {use_4bit}")
        print(f"[Snapshot Engine] Flash Attention 2: {use_flash_attention}")
        self.vlm_interface = Qwen2VLInterface(
            model_name=model_path,
            device_map=device_map,
            use_4bit=use_4bit,
            use_flash_attention=use_flash_attention,
            min_pixels=min_pixels,
            max_pixels=max_pixels
        )

    def _build_prompt(
        self,
        primary_type: str,
        category_uncertainty: Optional[str] = None,
        canonical_category_ids: Optional[list[str]] = None,
    ) -> str:
        """Build the common compact contract plus only relevant category rules."""
        category_ids = list(canonical_category_ids or [])
        if not category_ids:
            category_ids = list(
                normalize_category_labels(primary_type).canonical_categories
            )
        category_ids = [
            category for category in category_ids
            if category in self.CANONICAL_CATEGORY_DIRECTIVES
        ]
        category_directives = "\n".join(
            f"- {category}: {self.CANONICAL_CATEGORY_DIRECTIVES[category]}"
            for category in category_ids
        )
        if not category_directives:
            category_directives = (
                "- No unambiguous canonical hint is available. Use the generic "
                "contract and classify only what is clearly visible."
            )

        uncertainty_note = (
            f"\nCATEGORY HINT UNCERTAINTY:\n{category_uncertainty}\n"
            if category_uncertainty
            else ""
        )

        user_prompt = f"""
PRIMARY CONTENT TYPE: {primary_type}
CANONICAL CATEGORY HINTS: {', '.join(category_ids) if category_ids else 'none'}
{uncertainty_note}

Hints are not facts; verify from the frame. Do not force an ambiguous hint.
{self.CATEGORY_DISCOVERY}

CATEGORY-SPECIFIC REQUIREMENTS:
{category_directives}

FINAL CHECK: Verify unique occurrences, within/cross-category relations, arrowhead
direction and honest status. Output only the single JSON object defined above.
"""
        self._last_prompt_budget_parts = {
            "common_prompt": self.SYSTEM_PROMPT + user_prompt.replace(
                category_directives, "", 1
            ),
            "category_directives": category_directives,
        }
        return self.SYSTEM_PROMPT + user_prompt

    def _parse_json_response(self, text: str) -> Dict:
        """
        Parse VLM output into structured JSON with new unified format.

        Handles:
        - Markdown blocks (```json ... ```)
        - Extra whitespace
        - Trailing commas
        - Missing keys (uses defaults)
        - New unified format fields

        Args:
            text: Raw output from VLM

        Returns:
            Parsed dictionary with required keys (old + new format)
        """
        parse_started = time.monotonic()
        text = text.strip()
        trace_stage("vlm_json_parsing", "start", output_chars=len(text))
        try:
            result = json.loads(text)
        except json.JSONDecodeError:
            # Repair only documented wrapper noise, and only after a strict
            # parse failed, so exact code or math inside valid JSON is untouched.
            repaired = re.sub(r"^```(?:json)?\s*", "", text)
            repaired = re.sub(r"\s*```$", "", repaired)
            repaired = re.sub(
                r'("(?:[^"\\]|\\.)*")|,(\s*[}\]])',
                lambda match: match.group(1) or match.group(2),
                repaired,
            )
            try:
                result = json.loads(repaired)
            except json.JSONDecodeError as exc:
                print(
                    f"[Snapshot Engine] Failed to parse JSON: {exc} "
                    f"(output length {len(text)} characters)"
                )
                # The raw output is kept once, for debugging only. It must never
                # reach the fields downstream consumers read as visual facts.
                trace_stage(
                    "vlm_json_parsing", "failed", started_at=parse_started,
                    output_chars=len(text), error_type=type(exc).__name__,
                    error_position=exc.pos,
                )
                return {
                    "_error": True,
                    "_error_detail": f"Invalid JSON: {exc}",
                    "_raw_response": text,
                    "content_type": "unknown",
                    "detected_types": ["unknown"],
                    "visual_analysis": {},
                    "structural_description": "",
                    "reading_order": [],
                    "conceptual_hints": "",
                    "layout": "",
                    "text_readout": "",
                    "spatial_map": "",
                    "colors_styles": "",
                    "missing_elements": "Parse error",
                }

        if not isinstance(result, dict):
            trace_stage(
                "vlm_json_parsing", "failed", started_at=parse_started,
                output_chars=len(text), error_type="non_object",
            )
            return {
                "_error": True,
                "_error_detail": "Model output was JSON but not an object",
                "_raw_response": text,
                "content_type": "unknown",
                "detected_types": ["unknown"],
                "visual_analysis": {},
                "structural_description": "",
                "reading_order": [],
                "conceptual_hints": "",
                "layout": "",
                "text_readout": "",
                "spatial_map": "",
                "colors_styles": "",
                "missing_elements": "Parse error",
            }

        # Task 2B responses are normalized after deterministic canonical
        # assembly so their compact structure is not polluted with legacy keys.
        if result.get("schema") == COMPACT_OBSERVATION_SCHEMA:
            trace_stage(
                "vlm_json_parsing", "complete", started_at=parse_started,
                output_chars=len(text), schema=COMPACT_OBSERVATION_SCHEMA,
            )
            return result

        # Ensure new unified format fields exist
        new_required_fields = [
            "content_type", "detected_types", "visual_analysis",
            "structural_description", "reading_order", "conceptual_hints"
        ]

        # Set content_type if not present (use first detected type or unknown)
        if "content_type" not in result:
            detected = result.get("detected_types", [])
            result["content_type"] = detected[0] if detected else "unknown"

        # Set detected_types if not present (single type from content_type)
        if "detected_types" not in result or not result["detected_types"]:
            result["detected_types"] = [result.get("content_type", "unknown")]

        # Set visual_analysis if not present (empty object)
        if "visual_analysis" not in result:
            result["visual_analysis"] = {}

        # Set structural_description if not present (use layout)
        if "structural_description" not in result:
            result["structural_description"] = result.get("layout", "")

        # Set reading_order if not present (empty array)
        if "reading_order" not in result:
            result["reading_order"] = []

        # Set conceptual_hints if not present (empty string)
        if "conceptual_hints" not in result:
            result["conceptual_hints"] = ""

        # Ensure backward compatibility fields exist
        old_required_keys = ["layout", "text_readout", "spatial_map", "colors_styles", "missing_elements"]
        for key in old_required_keys:
            if key not in result:
                if key == "missing_elements":
                    result[key] = None  # Use actual None, not empty string
                else:
                    result[key] = ""  # Default to empty string

        # Also convert string "null" to actual None for missing_elements
        if result.get("missing_elements") == "null":
            result["missing_elements"] = None

        trace_stage(
            "vlm_json_parsing", "complete", started_at=parse_started,
            output_chars=len(text), schema="legacy",
        )
        return result

    @staticmethod
    def _assess_truncation(
        response: Optional[VLMResponse], token_limit: Optional[int]
    ) -> tuple[bool, str, str | None]:
        """Prefer server completion metadata and explicitly classify fallback use."""

        if response is None:
            return False, "no_response", None
        finish_reason = getattr(response, "finish_reason", None)
        if finish_reason == "length":
            return True, "finish_reason", finish_reason
        if finish_reason == "stop":
            return False, "finish_reason", finish_reason
        if finish_reason is not None:
            # This extraction path does not request tools or content filters.
            # Unknown terminal states must not upgrade evidence to complete.
            return True, "unknown_finish_reason", finish_reason

        token_count_at_limit = bool(
            token_limit
            and getattr(response, "eval_count", 0) > 0
            and getattr(response, "eval_count", 0) >= token_limit
        )
        return token_count_at_limit, "token_count_fallback", None

    @staticmethod
    def _failure_from_exception(exc: Exception) -> Dict[str, Any]:
        """Classify a request failure; ``retryable`` means a retry may help."""

        if isinstance(exc, VLMAuthenticationError):
            return {"code": "vlm_authentication_failed", "retryable": False}
        if isinstance(exc, VLMContextBudgetError):
            return {"code": "vlm_context_budget_exceeded", "retryable": False}
        if isinstance(exc, VLMRemoteError):
            return {"code": "vlm_remote_rejected", "retryable": False}
        if isinstance(exc, (VLMTimeoutError, VLMInterfaceError)):
            return {"code": "vlm_remote_unavailable", "retryable": True}
        return {"code": "vlm_request_failed", "retryable": True}

    def _apply_parse_failure(
        self,
        snapshot: Dict[str, Any],
        response: VLMResponse,
        token_limit: Optional[int],
    ) -> None:
        """Separate genuine truncation from malformed output using metadata."""

        truncated, detection, finish_reason = self._assess_truncation(
            response, token_limit
        )
        tokens = getattr(response, "eval_count", 0)
        if truncated and detection != "unknown_finish_reason":
            code = "vlm_output_truncated"
            summary = (
                f"Qwen output was cut off at {tokens} of {token_limit} tokens "
                f"(finish_reason={finish_reason})"
            )
        else:
            code = "vlm_output_malformed"
            summary = (
                f"Qwen returned malformed JSON after {tokens} tokens "
                f"(finish_reason={finish_reason})"
            )
        snapshot["_error_detail"] = f"{summary}: {snapshot.get('_error_detail')}"
        snapshot["_failure"] = {
            "code": code,
            "retryable": True,
            "finish_reason": finish_reason,
            "completion_tokens": tokens,
        }

    @staticmethod
    def _diagnose_extraction_quality(evidence: VisualEvidence) -> None:
        """Flag observable gaps without inferring facts or merging occurrences.

        Run only after contract/reference validation. Diagnostics describe the
        returned observation, not scientific correctness against the unseen image.
        """
        if evidence.extraction_status in {"failed", "not_attempted"}:
            return

        diagnostics = []

        def report(code: str, message: str, target: str = "scene") -> None:
            diagnostics.append(ValidationDiagnostic(
                code=f"extraction.quality.{code}", message=message, target_id=target,
            ))

        # IDs and reading-order indices cannot establish distinct occurrences.
        # Include all observed properties/locations so repeated labels alone do
        # not flag distinct objects. Even exact matches are candidates, not merges.
        seen_regions = {}
        for region in evidence.regions:
            if not region.attributes.structural_description or not any(
                element.label or element.exact_text or element.description
                for element in region.elements
            ):
                continue
            content = region.model_dump(mode="json", exclude={"id", "reading_order_index"})
            content["elements"] = [element.model_dump(
                mode="json", exclude={"id", "parent_id", "child_ids", "source_ref"}
            ) for element in region.elements]
            signature = json.dumps(content, sort_keys=True, ensure_ascii=False)
            if signature in seen_regions:
                report(
                    "possible_duplicate_region",
                    f"Region repeats the observed content and location of {seen_regions[signature]}; "
                    "distinct occurrences are not established. Preserved both for review.",
                    region.id,
                )
            else:
                seen_regions[signature] = region.id

        structure = evidence.structural_description
        if len(evidence.regions) > 1:
            spatial_types = {"left_of", "right_of", "above", "below", "inside", "contains"}
            region_ids = {region.id for region in evidence.regions}
            located_by_relation = any(
                relation.relation in spatial_types
                and (relation.source_id in region_ids or relation.target_id in region_ids)
                for relation in evidence.relations
            )
            if not located_by_relation and not any(
                region.position or region.bbox_normalized for region in evidence.regions
            ):
                report("missing_region_positions", "Multiple regions have no structured positions, bounds or spatial relations.")
            # Do not require reading order for an unordered image. An emitted
            # index sequence does establish that the observation intended one.
            if (
                sum(region.reading_order_index is not None for region in evidence.regions) > 1
                and not structure.reading_order
            ):
                report("missing_reading_order_refs", "Region order indices were supplied but structure.reading_order has no refs.")

        # Only categorical contradictions: do not guess at field physics,
        # symmetry, or reciprocal edges which may be valid in a network.
        inverse_types = {"right_of": "left_of", "below": "above", "follows": "precedes"}
        asymmetric_types = {"left_of", "above", "precedes"}
        seen_directions = set()
        for relation in evidence.relations:
            if relation.evidence_status != "supported":
                continue
            kind, source, target = relation.relation, relation.source_id, relation.target_id
            if kind in inverse_types:
                kind, source, target = inverse_types[kind], target, source
            if kind not in asymmetric_types:
                continue
            if source == target or (kind, target, source) in seen_directions:
                report("conflicting_spatial_order", "Supported spatial/order relations assert incompatible directions.", relation.id or "scene")
            seen_directions.add((kind, source, target))

        if diagnostics:
            evidence.validation_diagnostics.extend(diagnostics)
            if evidence.extraction_status == "complete":
                evidence.extraction_status = "partial"
            if evidence.evidence_status == "supported":
                evidence.evidence_status = "partially_supported"

    def _attach_visual_evidence(
        self,
        snapshot: Dict[str, Any],
        *,
        primary_type: str,
        frame_path: str,
        frame_id: Optional[str],
        timestamp_seconds: Optional[float],
        raw_category_labels: Optional[list[str]],
        canonical_category_ids: Optional[list[str]],
        classification_confidence: Optional[float],
        confidence_semantics: str,
        response: Optional[VLMResponse] = None,
        token_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Attach canonical evidence while retaining the legacy snapshot API."""

        context_budget = getattr(
            getattr(self, "vlm_interface", None),
            "last_context_budget",
            None,
        )
        effective_token_limit = (
            context_budget.get("effective_output_tokens", token_limit)
            if isinstance(context_budget, dict) else token_limit
        )
        metrics = {
            "model": getattr(response, "model", getattr(self, "model_name", None)),
            "latency_ms": getattr(response, "total_duration_ms", None),
            "prompt_tokens": getattr(response, "prompt_eval_count", 0),
            "completion_tokens": getattr(response, "eval_count", 0),
            "configured_output_token_limit": token_limit,
            "output_token_limit": effective_token_limit,
            "context_budget": context_budget,
        }
        possible_truncation, truncation_detection, finish_reason = (
            self._assess_truncation(response, effective_token_limit)
        )
        metrics["possible_truncation"] = possible_truncation
        metrics["finish_reason"] = finish_reason
        metrics["truncation_detection"] = truncation_detection
        provenance = {
            "provider": self.provider,
            "model": metrics["model"],
            "frame_path": frame_path,
            "classification_confidence": classification_confidence,
            "confidence_semantics": confidence_semantics,
            "latency_ms": metrics["latency_ms"],
            "prompt_tokens": metrics["prompt_tokens"],
            "completion_tokens": metrics["completion_tokens"],
            "configured_output_token_limit": token_limit,
            "output_token_limit": effective_token_limit,
            "context_budget": metrics["context_budget"],
            "possible_truncation": possible_truncation,
            "finish_reason": finish_reason,
            "truncation_detection": truncation_detection,
        }

        if snapshot.get("schema") == COMPACT_OBSERVATION_SCHEMA:
            compact, relation_normalization_count = normalize_compact_relations(snapshot)
            metrics["relation_normalization_count"] = relation_normalization_count
            try:
                evidence = assemble_compact_qwen_observation(
                    compact,
                    frame_id=frame_id,
                    timestamp_seconds=timestamp_seconds,
                    category_ids=canonical_category_ids or [],
                    raw_category_labels=raw_category_labels or [primary_type],
                    provenance=provenance,
                    possible_truncation=possible_truncation,
                )
            except Exception as exc:
                error_desc = f"{type(exc).__name__}: {exc}"
                fallback = {
                    "_error": True,
                    "_error_detail": error_desc,
                    "content_type": primary_type,
                    "detected_types": [primary_type],
                    "visual_analysis": {},
                    "structural_description": "",
                    "reading_order": [],
                    "conceptual_hints": "",
                    "layout": "",
                    "text_readout": "",
                    "spatial_map": "",
                    "colors_styles": "",
                    "missing_elements": f"Structured evidence validation failed: {error_desc}",
                    "_failure": {
                        "code": "vlm_contract_invalid",
                        "retryable": True,
                        "finish_reason": finish_reason,
                    },
                    "_structured_observation": compact,
                    "_vlm_metrics": metrics,
                }
                evidence = adapt_legacy_snapshot(
                    fallback,
                    frame_id=frame_id,
                    timestamp_seconds=timestamp_seconds,
                    category_ids=canonical_category_ids or [],
                    raw_category_labels=raw_category_labels or [primary_type],
                    provenance=provenance,
                )
                fallback["visual_evidence"] = evidence.to_schema_dict()
                return fallback

            self._diagnose_extraction_quality(evidence)
            evidence_dict = evidence.to_schema_dict()
            structure = evidence_dict["structural_description"]
            exact_text = "\n".join(
                item["text"] for item in evidence_dict.get("exact_content", [])
                if item.get("text")
            )
            visual_analysis = {
                "regions": evidence_dict.get("regions", []),
                "relations": evidence_dict.get("relations", []),
                "category_details": evidence_dict.get("category_details", {}),
                "uncertainties": evidence_dict.get("uncertainties", []),
            }
            unavailable = evidence_dict["extraction_status"] in {"failed", "not_attempted"}
            failure_fields: Dict[str, Any] = {}
            if unavailable:
                failure_fields = {
                    "_error_detail": "The model reported this frame as unreadable",
                    "_failure": {
                        "code": "evidence_reported_unavailable",
                        "retryable": False,
                        "finish_reason": finish_reason,
                    },
                }
            return {
                **failure_fields,
                "content_type": primary_type,
                "detected_types": evidence_dict.get("raw_category_labels", [])
                or evidence_dict.get("category_ids", []),
                "visual_analysis": visual_analysis,
                "structural_description": structure.get("overview") or "",
                "reading_order": structure.get("reading_order", []),
                "conceptual_hints": "",
                "layout": evidence_dict.get("global_layout") or "",
                "text_readout": exact_text,
                "spatial_map": structure.get("orientation") or "",
                "colors_styles": "",
                "missing_elements": "Structured visual evidence unavailable" if unavailable else None,
                "_error": unavailable,
                "_structured_observation": compact,
                "_vlm_metrics": metrics,
                "visual_evidence": evidence_dict,
            }

        legacy_source = dict(snapshot)
        legacy_source.pop("visual_evidence", None)
        legacy_source.pop("_vlm_metrics", None)
        evidence = adapt_legacy_snapshot(
            legacy_source,
            frame_id=frame_id,
            timestamp_seconds=timestamp_seconds,
            category_ids=canonical_category_ids or [],
            raw_category_labels=raw_category_labels or [primary_type],
            provenance=provenance,
        )
        snapshot["visual_evidence"] = evidence.to_schema_dict()
        snapshot["_vlm_metrics"] = metrics
        return snapshot

    def analyze_frame(
        self,
        frame_path: str,
        primary_type: str,
        classification_confidence: Optional[float] = None,
        confidence_semantics: str = "unknown",
        frame_id: Optional[str] = None,
        timestamp_seconds: Optional[float] = None,
        raw_category_labels: Optional[list[str]] = None,
        canonical_category_ids: Optional[list[str]] = None,
        ownership_check: Optional[Any] = None,
    ) -> Dict:
        """
        Analyze a STEM lecture frame and extract structured information.

        Args:
            frame_path: Absolute local path to JPEG image
            primary_type: Dominant content classification
                        (equation, graph, circuit, diagram, code, handwritten_notes,
                         biology, chemistry, text)

        Returns:
            JSON dictionary with structural visual analysis
        """
        # Handle GGUF backend (has analyze_frame method directly)
        if self.use_gguf and hasattr(self.vlm_interface, 'analyze_frame'):
            # GGUF engine has its own analyze_frame that returns parsed result
            return self.vlm_interface.analyze_frame(frame_path, primary_type)

        # Transformers or Modal backend
        # 1. Build prompt with category directive
        # Keep the existing directive vocabulary while normalizing known
        # legacy aliases (for example ``notes`` -> ``handwritten_notes``).
        # Ambiguous labels remain unchanged so the model still receives the
        # original hint rather than an invented category.
        prompt_type = prompt_category_for(primary_type)
        uncertainty = None
        if (
            confidence_semantics == "classifier"
            and classification_confidence is not None
            and classification_confidence < 0.40
        ):
            uncertainty = (
                f"The supplied '{prompt_type}' category is tentative; classifier "
                f"confidence is {classification_confidence:.3f}. Verify the frame "
                "and describe other applicable categories if present."
            )
        prompt = self._build_prompt(
            prompt_type,
            uncertainty,
            canonical_category_ids=canonical_category_ids,
        )

        # 2. Generate via VLM Interface
        token_limit = getattr(self, "structured_max_tokens", 384)
        try:
            response = self.vlm_interface.analyze(
                image_path_or_pil=frame_path,
                prompt=prompt,
                generation_params={
                    "max_new_tokens": token_limit,
                    "temperature": DEFAULT_TEMPERATURE,
                    "_context_budget_parts": getattr(
                        self, "_last_prompt_budget_parts", {}
                    ),
                }
            )
            # 3. Parse into structured JSON
            result = self._parse_json_response(response.text)
        except Exception as exc:
            error_desc = f"{type(exc).__name__}: {exc}"
            print(f"[Snapshot Engine] Frame analysis failed for {frame_path}: {error_desc}")
            if self.provider == PROVIDER_MODAL:
                # In Modal mode: NEVER fall back to local VLM!
                failed = self._create_failed_snapshot(error_desc, primary_type)
                failed["_failure"] = self._failure_from_exception(exc)
                return self._attach_visual_evidence(
                    failed,
                    primary_type=primary_type,
                    frame_path=frame_path,
                    frame_id=frame_id,
                    timestamp_seconds=timestamp_seconds,
                    raw_category_labels=raw_category_labels,
                    canonical_category_ids=canonical_category_ids,
                    classification_confidence=classification_confidence,
                    confidence_semantics=confidence_semantics,
                    token_limit=token_limit,
                )
            raise

        if result.get("_error"):
            self._apply_parse_failure(result, response, token_limit)

        # 4. Check for [ILLEGIBLE] text (OCR fallback placeholder)
        text_readout = result.get("text_readout", "")

        # Check if >20% of text is [ILLEGIBLE] for equation/handwritten_notes
        illegible_count = text_readout.count("[ILLEGIBLE]")
        text_length = len(text_readout.replace("[ILLEGIBLE]", "").strip())

        if text_length > 0 and (illegible_count / text_length) > 0.2:
            if primary_type.lower() in ["equation", "handwritten_notes"]:
                result["missing_elements"] = "OCR fallback required"
                print(f"[Snapshot Engine] High [ILLEGIBLE] content detected for {primary_type}")

        attached = self._attach_visual_evidence(
            result,
            primary_type=primary_type,
            frame_path=frame_path,
            frame_id=frame_id,
            timestamp_seconds=timestamp_seconds,
            raw_category_labels=raw_category_labels,
            canonical_category_ids=canonical_category_ids,
            classification_confidence=classification_confidence,
            confidence_semantics=confidence_semantics,
            response=response,
            token_limit=token_limit,
        )
        # One full-frame overview, followed only by bounded detail checks.
        # Preserve failed overviews rather than silently replacing them.
        if not attached.get("_error") and self.provider == PROVIDER_MODAL:
            from .evidence_refinement import refine_critical_details
            attached = refine_critical_details(
                attached, frame_path, self.vlm_interface, ownership_check=ownership_check,
            )
        return attached

    def cleanup(self):
        """
        Clean up VLM Engine resources.

        Releases GPU memory and deletes model references.
        """
        print("[Snapshot Engine] Cleaning up...")
        if hasattr(self, "vlm_interface") and self.vlm_interface is not None:
            self.vlm_interface.cleanup()
        print("[Snapshot Engine] Cleanup complete")
