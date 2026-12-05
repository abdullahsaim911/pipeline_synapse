"""Turn a VLM snapshot into the evidence sections of the explanation prompt.

Mixed into ``LLMSynthesizer``; methods read limits and category tables
(e.g. ``MAX_CANONICAL_PROMPT_CHARS``, ``LEGACY_CATEGORY_IDS``) from that class.
"""

import copy
import json
import re
from typing import Any, Dict, Optional, List
from visual_evidence.notation import integral_differentials
from synchronizer.synchronizer import _flatten_detail


class EvidenceFormattingMixin:
    """Evidence selection, compaction and formatting for synthesis prompts."""

    @classmethod
    def _prune_empty(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: cleaned
                for key, item in value.items()
                if (cleaned := cls._prune_empty(item)) not in (None, "", [], {})
            }
        if isinstance(value, list):
            return [
                cleaned for item in value
                if (cleaned := cls._prune_empty(item)) not in (None, "", [], {})
            ]
        return value

    @classmethod
    def _bounded_json(cls, value: Any, max_chars: int) -> str:
        """Fit complete records, never clipped notation or a fragmentary JSON preview."""
        cleaned = cls._prune_empty(value)
        encode = lambda data: json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        serialized = encode(cleaned)
        if len(serialized) <= max_chars:
            return serialized
        if isinstance(cleaned, dict) and isinstance(cleaned.get("attention_groups"), list):
            groups = cleaned["attention_groups"]
            result = {key: item for key, item in cleaned.items() if key != "attention_groups"}
            result.update(attention_groups=[], payload_truncated=True,
                          _omitted_items=sum(len(group["items"]) for group in groups))
            kept = 0
            for group in groups:
                target = {key: item for key, item in group.items() if key != "items"}
                target["items"] = []
                result["attention_groups"].append(target)
                for item in group["items"]:
                    target["items"].append(item)
                    if len(encode(result)) > max_chars:
                        target["items"].pop()
                    else:
                        kept += 1
                if not target["items"]:
                    result["attention_groups"].pop()
            result["_omitted_items"] -= kept
            if len(encode(result)) <= max_chars:
                return encode(result)
        if isinstance(cleaned, dict) and isinstance(cleaned.get("facts"), list):
            items = cleaned["facts"]
            result = {key: item for key, item in cleaned.items() if key != "facts"}
            result.update(facts=[], payload_truncated=True, _omitted_items=len(items))
            for item in items:
                result["facts"].append(item)
                if len(encode(result)) > max_chars:
                    result["facts"].pop()
            result["_omitted_items"] = len(items) - len(result["facts"])
            if len(encode(result)) <= max_chars:
                return encode(result)
        fallback = encode({"payload_truncated": True, "reason": "Complete source records exceed the bound; do not claim exhaustive coverage."})
        return fallback if len(fallback) <= max_chars else '{"payload_truncated":true}'

    @staticmethod
    def _bounded_text(value: Any, max_chars: int) -> str:
        text = str(value or "")
        if len(text) <= max_chars:
            return text
        end = max_chars
        while True:
            marker = f" [TRANSCRIPT TRUNCATED: {len(text) - end} CHARS OMITTED]"
            next_end = max(0, max_chars - len(marker))
            if next_end == end:
                return text[:end] + marker
            end = next_end

    def _compact_canonical_payload(self, evidence: Dict) -> Dict:
        """A prompt-only projection: each source value appears once, IDs retain scope."""
        evidence = copy.deepcopy(evidence)
        unusable = {"ambiguous_or_conflicting", "unavailable_or_unreadable"}
        unavailable_exact = [item for item in evidence.get("exact_content", []) if item.get("status") in unusable]
        blocked_refs = {item.get("source_ref") for item in unavailable_exact if item.get("source_ref")}
        blocked_texts = [item["text"] for item in unavailable_exact if item.get("text")]
        evidence["exact_content"] = [item for item in evidence.get("exact_content", []) if item.get("status") not in unusable]
        for region in evidence.get("regions", []):
            if any(node["id"] in blocked_refs for node in region.get("elements", [])):
                region["attributes"] = {}
            for node in region.get("elements", []):
                if node["id"] in blocked_refs:
                    for key in ("exact_text", "label", "attributes"):
                        node.pop(key, None)
                    node["description"] = "Its exact content could not be established reliably."
                    node["evidence_status"] = "ambiguous_or_conflicting"
        if unavailable_exact:
            # Free-form summaries/details may repeat a rejected literal. They
            # cannot provide a second route for it into the model's context.
            evidence.pop("global_layout", None)
            structure = evidence.get("structural_description") or {}
            evidence["structural_description"] = {key: value for key, value in structure.items() if key == "reading_order"}

            def omit_rejected_literals(value):
                if isinstance(value, str):
                    return None if any(text == value or len(text) >= 4 and text in value for text in blocked_texts) else value
                if isinstance(value, list):
                    return [cleaned for item in value if (cleaned := omit_rejected_literals(item)) is not None]
                if isinstance(value, dict):
                    return {key: cleaned for key, item in value.items() if (cleaned := omit_rejected_literals(item)) is not None}
                return value

            evidence["category_details"] = omit_rejected_literals(evidence.get("category_details") or {})
        regions, elements, descriptions, attributes, hierarchy = [], [], [], [], []
        exact = copy.deepcopy(evidence.get("exact_content") or [])
        exact_sources = {(item.get("source_ref"), item.get("text"), item.get("status")) for item in exact}
        hierarchy_pairs = set()
        for region in evidence.get("regions") or []:
            if not isinstance(region, dict):
                continue
            regions.append({key: region.get(key) for key in (
                "id", "category_ids", "position", "bbox_normalized", "evidence_status"
            )})
            if region.get("position"):
                regions[-1].pop("bbox_normalized", None)
            for field, value in (region.get("attributes") or {}).items():
                for text in value if isinstance(value, list) else [value]:
                    if text:
                        descriptions.append({"source_ref": region.get("id"), "role": field, "text": text})
            for element in region.get("elements") or []:
                if not isinstance(element, dict):
                    continue
                node = {key: element.get(key) for key in (
                    "id", "kind", "evidence_status", "category_ids", "label", "position",
                    "bbox_normalized", "parent_id", "source_ref",
                )}
                node["region_id"] = region.get("id")
                if node.get("position"):
                    node.pop("bbox_normalized", None)
                text = element.get("exact_text")
                if text:
                    if (element.get("id"), text, element.get("evidence_status")) not in exact_sources:
                        exact.append({"source_ref": element.get("id"), "text": text, "status": element.get("evidence_status")})
                    if node.get("label") == text:
                        node.pop("label")
                elements.append(node)
                if element.get("description"):
                    descriptions.append({"source_ref": element.get("id"), "text": element["description"]})
                for field, value in (element.get("attributes") or {}).items():
                    if value not in (None, "", [], {}):
                        attributes.append({"source_ref": element.get("id"), field: value})
                pairs = [(element.get("id"), child) for child in element.get("child_ids") or []]
                if element.get("parent_id"):
                    pairs.append((element["parent_id"], element.get("id")))
                for pair in pairs:
                    if pair not in hierarchy_pairs:
                        hierarchy_pairs.add(pair)
                        hierarchy.append({"parent_id": pair[0], "child_id": pair[1]})
        details = []
        for category, fields in (evidence.get("category_details") or {}).items():
            for field, value in (fields or {}).items():
                for item in value if isinstance(value, list) else [value]:
                    if item not in (None, "", [], {}):
                        details.append({"category": category, "field": field, "value": [item] if isinstance(value, list) else item})
        structure = evidence.get("structural_description") or {}
        limits = []
        for item in unavailable_exact:
            limits.append({"target_id": item.get("source_ref") or "scene",
                           "reason": "Exact content is unresolved and excluded; do not reconstruct it from context."})
        seen_limits = set()
        for diagnostic in evidence.get("validation_diagnostics") or []:
            code = str(diagnostic.get("code") or "")
            target = diagnostic.get("target_id") or "scene"
            if "conflict" in code and (target, "conflict") not in seen_limits:
                seen_limits.add((target, "conflict"))
                limits.append({"target_id": target, "reason": "Upstream conflict: do not assert this relationship confidently."})
        projected = {
            "schema_version": evidence.get("schema_version"),
            "extraction_status": evidence.get("extraction_status"),
            "evidence_status": evidence.get("evidence_status"),
            "category_ids": evidence.get("category_ids"), "regions": regions, "elements": elements,
            "exact_content": exact, "relations": evidence.get("relations"),
            "descriptions": descriptions, "attributes": attributes, "hierarchy": hierarchy,
            "category_details": details, "uncertainties": evidence.get("uncertainties"),
            "limitations": limits,
            "structure": {key: structure.get(key) for key in (
                "overview", "orientation", "reading_order", "hierarchy_notes", "topology_notes", "uncertainties"
            )},
        }
        if evidence.get("global_layout") != structure.get("overview"):
            projected["structure"]["layout"] = evidence.get("global_layout")
        return self._prune_empty(projected)

    def _select_canonical_payload(self, snapshot: Dict, max_chars: Optional[int] = None) -> Dict:
        """Pack whole source records plus their identity/graph dependencies."""
        payload = self._compact_canonical_payload(snapshot["visual_evidence"])
        facts = self._priority_coverage_payload(snapshot.get("coverage_plan") or {}).get("facts", [])
        rank_by_ref = {}
        usable_by_ref = {}
        for index, fact in enumerate(facts):
            for ref in fact.get("source_refs") or []:
                rank_by_ref.setdefault(ref, index)
                usable_by_ref[ref] = usable_by_ref.get(ref, False) or (
                    fact.get("transcript_coverage") != "not_usable"
                    and fact.get("evidence_reliability") not in {"ambiguous", "unavailable"}
                )
        node_categories = {item["id"]: item.get("category_ids") or payload.get("category_ids", []) for item in payload.get("regions", [])}
        for item in payload.get("elements", []):
            node_categories[item["id"]] = item.get("category_ids") or node_categories.get(item.get("region_id"), payload.get("category_ids", []))
        entries = []
        for section in ("exact_content", "relations", "hierarchy", "attributes", "descriptions",
                        "elements", "regions", "category_details", "uncertainties", "limitations", "structure"):
            values = [{key: value} for key, value in payload.get(section, {}).items()] if section == "structure" else payload.get(section, [])
            for item in values:
                refs = [item[key] for key in ("source_ref", "source_id", "target_id", "parent_id", "child_id", "region_id") if item.get(key)]
                if section == "structure":
                    refs = list(item.get("reading_order") or [])
                categories = list(dict.fromkeys(cat for ref in [item.get("id"), *refs] for cat in node_categories.get(ref, [])))
                if section == "category_details":
                    categories = [self.LEGACY_CATEGORY_IDS.get(item["category"])]
                importance = 0 if section in {"exact_content", "relations", "hierarchy", "limitations"} else 1
                if section == "attributes":
                    importance = 0 if set(item) & {"unit", "value", "state", "symbol", "charge", "polarity", "direction", "row_index", "column_index", "indentation_level"} else 2
                own_ref = item.get("id") or item.get("source_ref")
                unusable = ((item.get("evidence_status") or item.get("status")) in {"ambiguous_or_conflicting", "unavailable_or_unreadable"}
                            or own_ref in usable_by_ref and not usable_by_ref[own_ref])
                rank = (unusable, importance, min((rank_by_ref.get(ref, len(facts)) for ref in [item.get("id"), *refs]), default=len(facts)), len(entries))
                entries.append((section, item, refs, [cat for cat in categories if cat], rank))
        nodes = {item["id"]: index for index, (_, item, _, _, _) in enumerate(entries) if item.get("id")}
        # A node ID/kind alone cannot describe an unlabeled visible occurrence.
        # Keep its observed meaning with every selected endpoint, including
        # independently checked arrows. Never pack an empty identity shell.
        meanings = {}
        for index, (section, item, _, _, _) in enumerate(entries):
            if section == "descriptions" and not item.get("role"):
                meanings.setdefault(item.get("source_ref"), []).append(index)
        table_headers = [index for index, (section, item, _, _, _) in enumerate(entries)
                         if section == "category_details" and item["category"] == "table" and "header" in item["field"]]
        dependencies = []
        for section, item, refs, _, _ in entries:
            required = [nodes[ref] for ref in refs if ref in nodes]
            if section == "elements":
                required += meanings.get(item.get("id"), [])
            if section == "category_details" and item["category"] == "table" and item["field"] == "cells":
                required += table_headers
            dependencies.append(required)
        order = sorted(range(len(entries)), key=lambda index: entries[index][4])
        covered, seeds = set(), []
        for index in order:
            section, _, _, categories, _ = entries[index]
            if not entries[index][4][0] and section not in {"structure", "regions", "uncertainties"} and set(categories) - covered:
                seeds.append(index)
                covered.update(categories)
        seed_set = set(seeds)
        order = seeds + [index for index in order if index not in seed_set]
        encode = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        result = {key: payload[key] for key in ("schema_version", "extraction_status", "evidence_status", "category_ids") if key in payload}
        totals = {}
        for section, *_ in entries:
            totals[section] = totals.get(section, 0) + 1
        # Reserve the largest omission notice before selecting any content.
        critical_total = sum(not rank[0] and rank[1] == 0 for _, _, _, _, rank in entries)
        notice = {"payload_truncated": True, "_omitted_items": totals, "critical_records_omitted": critical_total}
        used = len(encode({**result, **notice}))
        costs = [len(encode(item)) + (1 if section != "structure" else -1) for section, item, *_ in entries]
        selected, sections = set(), set()
        for index in order:
            pending, closure = [index], set()
            while pending:
                current = pending.pop()
                if current not in selected and current not in closure:
                    closure.add(current)
                    pending.extend(dependencies[current])
            new_sections = {entries[current][0] for current in closure} - sections
            cost = sum(costs[current] for current in closure)
            cost += sum(len(encode(section)) + 4 for section in new_sections)
            if used + cost <= (self.MAX_CANONICAL_PROMPT_CHARS if max_chars is None else max_chars):
                selected.update(closure)
                sections.update(new_sections)
                used += cost
        omitted = {}
        for index, (section, item, _, _, _) in enumerate(entries):
            if index in selected:
                if section == "structure":
                    result.setdefault(section, {}).update(item)
                else:
                    result.setdefault(section, []).append(item)
            else:
                omitted[section] = omitted.get(section, 0) + 1
        if omitted:
            result.update(payload_truncated=True, _omitted_items=omitted,
                          critical_records_omitted=sum(not entries[index][4][0] and entries[index][4][1] == 0 for index in range(len(entries)) if index not in selected))
        # Share literal descriptions only after selection. Separate IDs remain
        # separate objects; their quoted wording need not be repeated verbatim.
        shared = {}
        for item in result.get("descriptions", []):
            key = (item.get("role"), json.dumps(item["text"], ensure_ascii=False))
            if key not in shared:
                shared[key] = {key: value for key, value in item.items() if key != "source_ref"}
                shared[key]["source_refs"] = []
            shared[key]["source_refs"].append(item["source_ref"])
        if shared:
            result["descriptions"] = []
            for item in shared.values():
                if len(item["source_refs"]) == 1:
                    item["source_ref"] = item.pop("source_refs")[0]
                result["descriptions"].append(item)
        return result

    def _format_canonical_evidence(self, vlm_snapshot: Dict) -> str:
        """Return bounded canonical evidence without mutating exact content."""

        evidence = vlm_snapshot.get("visual_evidence")
        if not isinstance(evidence, dict):
            legacy = {
                key: copy.deepcopy(vlm_snapshot.get(key))
                for key in (
                    "detected_types", "text_readout", "visual_analysis", "layout",
                    "spatial_map", "structural_description", "reading_order",
                )
                if vlm_snapshot.get(key) not in (None, "", [], {})
            }
            return self._bounded_json({"legacy_visual_evidence": legacy}, self.MAX_CANONICAL_PROMPT_CHARS)
        return self._bounded_json(
            self._select_canonical_payload(vlm_snapshot), self.MAX_CANONICAL_PROMPT_CHARS
        )

    @staticmethod
    def _narration_projection(canonical: Dict) -> Dict:
        """Put each unique description beside its owner without repeating facts.

        The selector and coverage matcher keep the canonical representation.
        This lossless prompt view reduces joins for the small language model;
        shared descriptions retain their explicit source_refs.
        """
        result = copy.deepcopy(canonical)
        nodes = {node["id"]: node for section in ("regions", "elements")
                 for node in result.get(section, [])}
        shared = []
        for record in result.pop("descriptions", []):
            ref = record.get("source_ref")
            if ref in nodes:
                nodes[ref].setdefault("observations", []).append(
                    {key: value for key, value in record.items() if key != "source_ref"}
                )
            else:
                shared.append(record)
        if shared:
            result["descriptions"] = shared
        regions = {region["id"]: region for region in result.get("regions", [])}
        unassigned = []
        for node in result.pop("elements", []):
            region = regions.get(node.get("region_id"))
            if region is None:
                unassigned.append(node)
                continue
            node.pop("region_id", None)
            if node.get("parent_id") == region["id"]:
                node.pop("parent_id")  # Nesting already expresses this scope.
            region.setdefault("elements", []).append(node)
        if unassigned:
            result["elements"] = unassigned
        return result

    def _priority_coverage_payload(self, plan: Dict, prioritize: bool = True) -> Dict:
        importance_rank = {"critical": 0, "important": 1, "supporting": 2}
        coverage_rank = {
            "unspoken": 0, "spoken_partial": 1, "uncertain_match": 2,
            "spoken_explicit": 3, "not_usable": 4,
        }
        type_rank = {
            "exact_content": 0, "relation": 1, "hierarchy": 2, "spatial": 3,
            "structure": 4, "attribute": 5, "reading_order": 6, "component": 7,
            "category_detail": 8,
        }
        facts = [fact for fact in (plan.get("facts") or []) if isinstance(fact, dict)]
        if prioritize:
            facts.sort(key=lambda fact: (
                fact.get("transcript_coverage") == "not_usable" or fact.get("evidence_reliability") in {"ambiguous", "unavailable"},
                importance_rank.get(fact.get("importance"), 9),
                coverage_rank.get(fact.get("transcript_coverage"), 9),
                type_rank.get(fact.get("fact_type"), 9),
                str(fact.get("fact_id", "")),
            ))
        compact_facts = [{
            key: copy.deepcopy(fact.get(key))
            for key in (
                "fact_id", "fact_type", "description", "source_refs", "category_ids",
                "importance", "evidence_reliability", "evidence_status",
                "uncertainty_reasons", "transcript_coverage", "missing_information",
            )
            if fact.get(key) not in (None, "", [], {})
        } for fact in facts]
        return self._prune_empty({
            "schema": plan.get("schema"),
            "method": plan.get("method"),
            "coverage_counts": copy.deepcopy(plan.get("coverage_counts")),
            "truncated": plan.get("truncated"),
            "omitted_fact_count": plan.get("omitted_fact_count"),
            "total_fact_count": plan.get("total_fact_count"),
            "priority_order": (
                "critical missing/partial, exact and structural relations, supporting facts"
                if prioritize else "original Task 4 fact order"
            ),
            "facts": compact_facts,
        })

    def _attention_payload(self, snapshot: Dict, canonical: Dict, prioritize: bool) -> Dict:
        """Coverage is an attention index; source values stay in canonical records."""
        plan = snapshot.get("coverage_plan") or {}
        payload = self._priority_coverage_payload(plan, prioritize)
        nodes = {item["id"]: item for section in ("elements", "regions", "relations") for item in canonical.get(section, [])}
        exact = {(item.get("source_ref") or "scene", item["text"]) for item in canonical.get("exact_content", [])}
        names = {element["id"]: element.get("label") or element.get("exact_text") or str(element.get("kind") or "visual element").replace("_", " ")
                 for region in (snapshot.get("visual_evidence") or {}).get("regions", []) for element in region.get("elements", [])}
        statements = {item["text"] for item in canonical.get("descriptions", []) if isinstance(item.get("text"), str)}
        for value in canonical.get("structure", {}).values():
            statements.update(value if isinstance(value, list) else [value])
        attributes = set()
        attribute_fields = {}
        for item in canonical.get("attributes", []):
            ref = item["source_ref"]
            for key, value in item.items():
                if key == "source_ref":
                    continue
                if isinstance(value, (dict, list)):
                    for text in _flatten_detail(f"{names.get(ref, '')} {key.replace('_', ' ')}", value):
                        attributes.add((ref, text))
                        attribute_fields[(ref, text)] = {"field": key, "subclaim": text}
                else:
                    claim = (ref, f"{names.get(ref, '')} {key.replace('_', ' ')} is {value}")
                    attributes.add(claim)
                    attribute_fields[claim] = {"field": key}
        details = {}
        for item in canonical.get("category_details", []):
            fields = details.setdefault(item["category"], {})
            if isinstance(item["value"], list):
                fields.setdefault(item["field"], []).extend(item["value"])
            else:
                fields[item["field"]] = item["value"]
        detail_claims = set()
        for category, fields in details.items():
            if category == "programming":
                detail_claims.update(text for field, value in fields.items() for text in _flatten_detail(f"programming {field.replace('_', ' ')}", value))
            else:
                detail_claims.update(_flatten_detail(category.replace("_", " "), fields))
        detail_records = {}
        for index, item in enumerate(canonical.get("category_details", [])):
            prefix = f"{item['category'].replace('_', ' ')} {item['field'].replace('_', ' ')}"
            for claim in _flatten_detail(prefix, item["value"]):
                detail_records.setdefault(claim, []).append(index)
        kept = []
        for fact in payload.get("facts", []):
            refs, kind = fact.get("source_refs") or [], fact.get("fact_type")
            if any(ref != "scene" and ref not in nodes for ref in refs):
                continue
            description = fact.get("description", "")
            if kind == "exact_content" and not any((ref, description.split(":", 1)[-1].strip()) in exact for ref in refs):
                continue
            if kind == "structure" and description not in statements:
                continue
            if kind == "attribute" and not any((ref, description) in attributes for ref in refs):
                continue
            if kind == "category_detail" and description not in detail_claims:
                continue
            item = {key: value for key, value in fact.items() if key not in {"description", "missing_information"}}
            if kind == "attribute":
                item.update(next(attribute_fields[(ref, description)] for ref in refs if (ref, description) in attributes))
            if kind == "category_detail":
                item["detail_records"] = detail_records.get(description, [])
                if not item["detail_records"]:
                    item["subclaim"] = description  # A scalar bundle spans multiple detail fields.
            if kind == "exact_content":
                literal = description.split(":", 1)[-1].strip()
                item["exact_records"] = [index for index, source in enumerate(canonical.get("exact_content", []))
                                         if source["text"] == literal and (source.get("source_ref") or "scene") in refs]
            if kind == "structure":
                item["structure_fields"] = [key for key, value in canonical.get("structure", {}).items()
                                            if value == description or isinstance(value, list) and description in value]
            kept.append(item)
        groups = {}
        fields = ("fact_type", "importance", "transcript_coverage", "evidence_reliability", "evidence_status")
        for fact in kept:
            key = tuple(fact.get(field) for field in fields)
            group = groups.setdefault(key, {field: fact[field] for field in fields if field in fact})
            group.setdefault("items", []).append({name: value for name, value in fact.items() if name not in {*fields, "fact_id", "category_ids"} and value not in (None, "", [], {})})
        payload.pop("facts", None)
        payload["attention_groups"] = list(groups.values())
        payload["selected_fact_count"] = len(kept)
        omitted = len(plan.get("facts") or []) - len(kept)
        if omitted:
            payload.update(payload_truncated=True, source_facts_omitted=omitted)
        return payload

    def _format_coverage_plan(self, vlm_snapshot: Dict, prioritize: bool = True, canonical_payload: Optional[Dict] = None, max_chars: Optional[int] = None) -> str:
        """Return a bounded, priority-ordered Task 4 plan."""

        plan = vlm_snapshot.get("coverage_plan")
        if not isinstance(plan, dict):
            return json.dumps({
                "available": False,
                "instruction": "Compare transcript and evidence conservatively; do not assume coverage.",
            }, separators=(",", ":"))
        return self._bounded_json(
            self._attention_payload(vlm_snapshot, canonical_payload, prioritize) if canonical_payload is not None
            else self._priority_coverage_payload(plan, prioritize=prioritize),
            self.MAX_COVERAGE_PROMPT_CHARS if max_chars is None else max_chars,
        )

    def _resolve_category_ids(self, vlm_snapshot: Dict, content_type: str = "") -> List[str]:
        category_ids: List[str] = []
        evidence = vlm_snapshot.get("visual_evidence")
        if isinstance(evidence, dict):
            category_ids.extend(evidence.get("category_ids") or [])
        plan = vlm_snapshot.get("coverage_plan")
        if isinstance(plan, dict):
            for fact in plan.get("facts") or []:
                if isinstance(fact, dict):
                    category_ids.extend(fact.get("category_ids") or [])
        legacy_labels = [] if category_ids else list(vlm_snapshot.get("detected_types") or []) + [content_type]
        for label in legacy_labels:
            mapped = self.LEGACY_CATEGORY_IDS.get(str(label).strip().lower())
            if mapped:
                category_ids.append(mapped)
        return list(dict.fromkeys(
            category for category in category_ids if category in self.CATEGORY_NARRATION_DIRECTIVES
        ))

    def _category_directives(self, category_ids: List[str]) -> str:
        if not category_ids:
            return "- Unknown/legacy category: narrate only facts explicitly present in the supplied evidence."
        directives = [f"- {category}: {self.CATEGORY_NARRATION_DIRECTIVES[category]}" for category in category_ids]
        if len(category_ids) > 1:
            directives.append(
                "- Mixed frame: preserve each category and explicitly describe supported cross-category relations; do not collapse the frame to one type."
            )
        return "\n".join(directives)

    def _evidence_limitations(self, vlm_snapshot: Dict) -> str:
        limitations: List[str] = []
        evidence = vlm_snapshot.get("visual_evidence")
        if isinstance(evidence, dict):
            extraction_status = evidence.get("extraction_status")
            evidence_status = evidence.get("evidence_status")
            if extraction_status and extraction_status != "complete":
                limitations.append(f"extraction_status={extraction_status}")
            if evidence_status and evidence_status != "supported":
                limitations.append(f"evidence_status={evidence_status}")
            codes = [
                item.get("code") for item in (evidence.get("validation_diagnostics") or [])
                if isinstance(item, dict) and item.get("code")
            ]
            if any("truncat" in code for code in codes):
                limitations.append("Generation may be incomplete")
            if any("conflict" in code for code in codes):
                limitations.append("Conflicting source observations exist; do not resolve affected relationships by guessing")
            if any("duplicate" in code or "identity" in code for code in codes):
                limitations.append("Repeated descriptions do not prove identical objects")
            if any("missing" in code for code in codes):
                limitations.append("Some positions, reading order or other essential source information are missing")
            if any("category" in code for code in codes):
                limitations.append("Some category hints were unresolved; do not invent a category")
        metrics = vlm_snapshot.get("_vlm_metrics")
        if isinstance(metrics, dict) and metrics.get("possible_truncation"):
            limitations.append("vlm_output_possible_truncation")
        plan = vlm_snapshot.get("coverage_plan")
        if isinstance(plan, dict) and plan.get("truncated"):
            limitations.append(
                f"coverage_plan_omitted_facts={int(plan.get('omitted_fact_count') or 0)}"
            )
        if not limitations:
            return "No recorded extraction limitation. This still does not permit unsupported inference."
        return "; ".join(dict.fromkeys(limitations)) + ". Do not claim the description is exhaustive."

    def _spoken_math_hints(self, vlm_snapshot: Dict) -> str:
        evidence = vlm_snapshot.get("visual_evidence")
        if not isinstance(evidence, dict):
            return "None supplied."
        hints = []
        for item in evidence.get("exact_content") or []:
            if (not isinstance(item, dict) or item.get("notation") != "math" or not item.get("text")
                    or item.get("status") in {"ambiguous_or_conflicting", "unavailable_or_unreadable"}):
                continue
            exact = str(item["text"])
            # The legacy symbol replacer is not a scope-preserving math parser
            # (e.g. <= and grouped fractions). Do not inject a corrupted second
            # expression beside the authoritative source.
            hint = {"exact_source": exact, "spoken_hint": (
                "Speak the exact operators and grouping in exact_source. State numerator, "
                "denominator, exponent and bound scope explicitly; do not rewrite the expression."
            )}
            if "∫" in exact or re.search(r"\\+int\b", exact):
                differentials = integral_differentials(exact)
                if differentials:
                    hint["differential_readings"] = {
                        f"d{variable}": f"with respect to {variable}, not with respect to d{variable}"
                        for variable in differentials
                    }
            hints.append(hint)
        return self._bounded_json(hints, 4000) if hints else "None supplied."

    def _canonical_evidence_rules(self) -> str:
        return """
SOURCE AND GROUNDING RULES:
- Visual records describe the frame; teacher speech supplies the lecture explanation. A teacher statement need not be independently proved by the picture to be explained as lecture content.
- Preserve consequential labels, values, units, symbols, grouping, code indentation, directions and connections. Differently named or indexed variables are not necessarily unequal quantities.
- Never upgrade partial evidence to certainty or assert unreadable or ambiguous content. Qualify a partially supported detail locally, without turning the whole explanation into a confidence report.
- Do not invent visual parts, motion, mechanisms, teacher intent or execution. Never silently correct source notation. Field/vector arrows do not by themselves establish motion or energy flow.
- Distinguish a graphic mark's visible geometry from its encoded meaning. A ruler, marker, V-shape, color or connector has no established variable, magnitude or mechanism unless its mapping is supplied by a label, legend, explicit relation or relevant teacher statement. If no mapping is given, describe the geometry and leave its meaning unresolved; do not invent a plausible explanation.
- A written claim can be a proposed idea or a mistake. Use explicit teacher counterclaims to explain a disagreement; a question asking how or why is not itself a contradiction.
"""

    def _coverage_plan_rules(self) -> str:
        return """
CONTENT-SELECTION RULES:
- Prioritize critical unspoken facts and the missing portions of spoken_partial facts. Critical markers flag consequential details, not a requirement to recite every record.
- Treat uncertain_match as unresolved transcript alignment, not as proof that a supported visual fact is disputed. Avoid spoken_explicit repetition except essential orientation.
- Never assert not_usable facts. Omissions mean incomplete coverage, not unimportant facts.
- Attention groups reference source records, not new facts. Preserve separate object identities and select the core teaching point before secondary detail.
"""
