# Archived: legacy baseline explanation prompts

These `LLMSynthesizer` methods built the older ("legacy baseline") brief,
explanatory and detailed explanation prompts. Nothing called them any more,
so they were removed from `synthesizer/llm_synthesizer.py` during the codebase
cleanup. They are kept here, unchanged, at the request of the pipeline owner,
so the old prompt wording can be compared or restored later.

- Source: `synthesizer/llm_synthesizer.py`, class `LLMSynthesizer`
- Last commit containing them: `227ca77` (branch `refactor/codebase-cleanup`)
- Restore with: `git show 227ca77:synthesizer/llm_synthesizer.py`
- Methods (8): `_format_canonical_evidence_legacy_baseline`, `_canonical_evidence_rules_legacy_baseline`, `_format_coverage_plan_legacy_baseline`, `_coverage_plan_rules_legacy_baseline`, `_build_brief_prompt_legacy_baseline`, `_build_explanatory_prompt_legacy_baseline`, `_build_detailed_prompt_legacy_baseline`, `_get_cross_domain_explanations`

They depend on other `LLMSynthesizer` members that are still in the class
(for example `_select_canonical_payload`, `_mode_directive`).

```python
    def _format_canonical_evidence_legacy_baseline(self, vlm_snapshot: Dict) -> str:
        """Return the complete canonical block without altering exact content."""

        evidence = vlm_snapshot.get("visual_evidence")
        if not isinstance(evidence, dict):
            return "Not available; use the backward-compatible visual analysis."
        prompt_evidence = dict(evidence)
        # The raw model response is already retained in the persisted snapshot;
        # repeating it here would duplicate the complete canonical content.
        prompt_evidence.pop("legacy_snapshot", None)
        return json.dumps(prompt_evidence, ensure_ascii=False, separators=(",", ":"))

    def _canonical_evidence_rules_legacy_baseline(self) -> str:
        return """
CANONICAL EVIDENCE RULES:
- Treat canonical elements and relationships as the machine-readable source of truth.
- Preserve indispensable exact labels, values, units, symbols, code operators, grouping, branch labels, and connections.
- Use the structural overview, component placement, hierarchy, topology, and reading order to build a coherent mental model.
- State uncertainty specifically. Never upgrade partial, ambiguous, unreadable, or unavailable evidence to certainty.
- Never infer a connection, cause, result, teacher intent, or temporal change that is not supported by the evidence or transcript.
- Integrate five flexible functions where useful: orientation, structure, salient visual information, educational meaning, and lecture connection. They are not five compulsory paragraphs.
"""

    def _format_coverage_plan_legacy_baseline(self, vlm_snapshot: Dict) -> str:
        """Return the compact reconciliation plan without duplicating evidence."""

        plan = vlm_snapshot.get("coverage_plan")
        if not isinstance(plan, dict):
            return "Not available; compare transcript and evidence conservatively."
        return json.dumps(plan, ensure_ascii=False, separators=(",", ":"))

    def _coverage_plan_rules_legacy_baseline(self) -> str:
        return """
TRANSCRIPT-VISUAL COVERAGE RULES:
- Prioritize critical unspoken facts. Supply only the missing part of spoken_partial facts.
- Avoid repeating spoken_explicit facts unless a short reference is needed for coherence.
- Treat uncertain_match as unresolved; do not omit essential information solely on that label.
- Never state not_usable facts as true. Preserve their uncertainty or omit them.
- The coverage plan selects content; canonical visual evidence remains the factual source of truth.
"""

    def _build_brief_prompt_legacy_baseline(
        self,
        transcript_context: str,
        context: Dict,
        vlm_snapshot: Dict
    ) -> str:
        """
        Brief mode: Surface-level explanation.

        Focus: Essential visual elements + main concept + key connection.
        Quick overview for rapid understanding.
        """

        detected_types = vlm_snapshot.get("detected_types", [])
        visual_analysis = vlm_snapshot.get("visual_analysis", {})
        structural_description = vlm_snapshot.get("structural_description", "")
        conceptual_hints = vlm_snapshot.get("conceptual_hints", "")
        canonical_evidence = self._format_canonical_evidence_legacy_baseline(vlm_snapshot)

        previous_concepts = context.get("previous_concepts", [])

        return f"""
YOU ARE: Expert teacher for blind students. Your student cannot see the screen.

TASK: Generate a BRIEF, surface-level accessible explanation for this visual content.

EXPLANATION DEPTH: Surface level only. Cover essentials. Quick overview.

INPUT DATA:

1. CONTENT TYPES DETECTED: {', '.join(detected_types)}

2. VISUAL ANALYSIS (from VLM):
{json.dumps(visual_analysis, indent=2)}

3. STRUCTURAL DESCRIPTION:
{structural_description}

4. CONCEPTUAL HINTS:
{conceptual_hints}

5. CANONICAL VISUAL EVIDENCE:
{canonical_evidence}
{self._canonical_evidence_rules_legacy_baseline()}

6. TRANSCRIPT-VISUAL COVERAGE PLAN:
{self._format_coverage_plan_legacy_baseline(vlm_snapshot)}
{self._coverage_plan_rules_legacy_baseline()}

7. WHAT TEACHER IS SAYING:
"{transcript_context}"

8. PREVIOUS CONCEPTS:
{', '.join(previous_concepts) if previous_concepts else 'None'}

YOUR EXPLANATION - FOCUS ON THESE ELEMENTS:

1. QUICK VISUAL SNAPSHOT (Surface Level):
- Describe ONLY the most important visual elements
- Include every indispensable exact fact or relation even in Brief mode
- Use the structural_description for the essential layout
- Use spatial language: "On the screen, you'll find..."
- Build a basic mental image
- Don't go into detail about every element

2. WHAT'S BEING SHOWN (Core Concept):
- State the main concept or principle in simple terms
- What is the teacher demonstrating with this visual?
- Use the conceptual_hints as your guide

3. KEY CONNECTION (The Main Link):
- Make ONE clear connection between the visual and the concept
- How does the visual help understand the concept?
- Keep it simple and direct

ACCESSIBILITY:
- Use "you" and direct address
- Quick mental model building
- Clear, straightforward language
- No lengthy explanations or analogies

DEPTH GUIDELINE:
- Provide just enough information to understand what's happening
- Focus on the most important aspects
- Don't elaborate on details, exceptions, or related concepts
- Quick and to the point

OUTPUT: Brief, surface-level explanation. No minimum or maximum length - let depth guide you naturally.
"""

    def _build_explanatory_prompt_legacy_baseline(
        self,
        transcript_context: str,
        context: Dict,
        vlm_snapshot: Dict
    ) -> str:
        """
        Explanatory mode: Standard depth explanation.

        Focus: Complete visual description + full concept explanation + clear connections.
        Comprehensive but not exhaustive.
        """

        detected_types = vlm_snapshot.get("detected_types", [])
        visual_analysis = vlm_snapshot.get("visual_analysis", {})
        structural_description = vlm_snapshot.get("structural_description", "")
        reading_order = vlm_snapshot.get("reading_order", [])
        conceptual_hints = vlm_snapshot.get("conceptual_hints", "")
        canonical_evidence = self._format_canonical_evidence_legacy_baseline(vlm_snapshot)

        previous_concepts = context.get("previous_concepts", [])
        context_text = context.get("context_text", "")

        return f"""
YOU ARE: Expert teacher for blind students with 20+ years experience.
YOUR STUDENT: Cannot see the screen. Builds mental models through sound.

TASK: Generate a STANDARD-DEPTH accessible explanation for this visual content.

EXPLANATION DEPTH: Complete coverage. Cover all necessary aspects thoroughly but concisely.

INPUT DATA:

1. CONTENT TYPES DETECTED: {', '.join(detected_types)}

2. VISUAL ANALYSIS (from VLM):
{json.dumps(visual_analysis, indent=2)}

3. STRUCTURAL DESCRIPTION:
{structural_description}

4. READING ORDER (for mental navigation):
{'; '.join(reading_order) if reading_order else 'Not specified'}

5. CONCEPTUAL HINTS (from VLM):
{conceptual_hints}

6. CANONICAL VISUAL EVIDENCE:
{canonical_evidence}
{self._canonical_evidence_rules_legacy_baseline()}

7. TRANSCRIPT-VISUAL COVERAGE PLAN:
{self._format_coverage_plan_legacy_baseline(vlm_snapshot)}
{self._coverage_plan_rules_legacy_baseline()}

8. WHAT TEACHER IS SAYING:
"{transcript_context}"

9. SURROUNDING CONTEXT:
"{context_text}"

10. PREVIOUS CONCEPTS MENTIONED:
{', '.join(previous_concepts) if previous_concepts else 'None'}

YOUR EXPLANATION - FOCUS ON THESE ELEMENTS:

1. COMPLETE VISUAL DESCRIPTION:
- Use the structural_description and reading_order thoroughly
- Build a complete mental model for your student
- Describe ALL important visual elements
- Use spatial language consistently
- For graphs: describe curve movement, axes, key points, relationship
- For equations: reading order, element positions, structure
- For diagrams: all elements, positions, relationships
- "To visualize this, imagine..." when helpful
- Don't skip important details

2. WHAT THE TEACHER IS EXPLAINING:
- Summarize what the teacher is saying about this visual
- Connect teacher's words to the visual elements
- Explain the context in the lecture
- "Your teacher is showing this to explain..."

3. THE CONCEPT BEING EXPLAINED:
- Explain the underlying principle, law, or formula clearly
- Use the conceptual_hints as your starting point
- Expand with your knowledge appropriately
- Connect to previous concepts if relevant: {', '.join(previous_concepts) if previous_concepts else 'none'}
- Include the essential meaning and significance

4. HOW THE VISUAL LINKS TO THE CONCEPT:
- Make explicit connections between visual elements and concept aspects
- Explain WHY this visual helps understand the concept
- Use specific details from the visual_analysis
- "The [visual element] shows [behavior], which represents [concept aspect]"
- Show cause-and-effect relationships
- Make the connection clear and understandable

ACCESSIBILITY TECHNIQUES:
- "To visualize this, imagine..."
- "Think of it like..."
- Use analogies when they help understanding
- Speak directly to "you"
- Build mental models step by step

DEPTH GUIDELINE:
- Cover all necessary aspects completely
- Be thorough but don't over-explain
- Include important details
- Don't go into edge cases, exceptions, or tangential topics
- Standard teaching depth - what you'd explain in a lecture

OUTPUT: Standard-depth explanation. Let the content determine the length naturally.
"""

    def _build_detailed_prompt_legacy_baseline(
        self,
        transcript_context: str,
        context: Dict,
        vlm_snapshot: Dict
    ) -> str:
        """
        Detailed mode: Deep exploration explanation.

        Focus: Exhaustive visual description + deep conceptual framework + multiple connections + cross-domain.
        Comprehensive coverage for thorough understanding.
        """

        detected_types = vlm_snapshot.get("detected_types", [])
        visual_analysis = vlm_snapshot.get("visual_analysis", {})
        structural_description = vlm_snapshot.get("structural_description", "")
        reading_order = vlm_snapshot.get("reading_order", [])
        conceptual_hints = vlm_snapshot.get("conceptual_hints", "")

        previous_concepts = context.get("previous_concepts", [])
        related_principles = context.get("related_principles", [])
        topic_timeline = context.get("topic_timeline", {})
        context_text = context.get("context_text", "")
        canonical_evidence = self._format_canonical_evidence_legacy_baseline(vlm_snapshot)

        # Get cross-domain knowledge
        cross_domain = self._get_cross_domain_explanations(detected_types[0] if detected_types else "unknown", previous_concepts)

        return f"""
YOU ARE: Expert teacher for blind students with 20+ years experience.
YOUR STUDENT: Cannot see the screen. Builds mental models through sound.

TASK: Generate an EXHAUSTIVE, DEEP accessible explanation for this visual content.

EXPLANATION DEPTH: Comprehensive and deep. Explore fully, make connections, provide rich context.

INPUT DATA:

1. CONTENT TYPES DETECTED: {', '.join(detected_types)}

2. VISUAL ANALYSIS (from VLM):
{json.dumps(visual_analysis, indent=2)}

3. STRUCTURAL DESCRIPTION:
{structural_description}

4. READING ORDER (for mental navigation):
{'; '.join(reading_order) if reading_order else 'Not specified'}

5. CONCEPTUAL HINTS (from VLM):
{conceptual_hints}

6. CANONICAL VISUAL EVIDENCE:
{canonical_evidence}
{self._canonical_evidence_rules_legacy_baseline()}

7. TRANSCRIPT-VISUAL COVERAGE PLAN:
{self._format_coverage_plan_legacy_baseline(vlm_snapshot)}
{self._coverage_plan_rules_legacy_baseline()}

8. WHAT TEACHER IS SAYING:
"{transcript_context}"

9. FULL LECTURE CONTEXT (±2 minutes):
"{context_text}"

10. PREVIOUS CONCEPTS MENTIONED:
{', '.join(previous_concepts) if previous_concepts else 'None'}

11. RELATED PRINCIPLES:
{', '.join(related_principles) if related_principles != 'None' else 'various principles'}

12. TOPIC TIMELINE:
{topic_timeline}

13. CROSS-DOMAIN CONNECTIONS:
{cross_domain}

YOUR EXPLANATION - FOCUS ON THESE ELEMENTS:

1. EXHAUSTIVE VISUAL DESCRIPTION:
- Use the structural_description and reading_order extensively
- Build a complete, detailed mental model
- Describe EVERYTHING that matters - no important element left out
- Use spatial language systematically throughout
- For graphs: complete curve description, all axes details, every key point, full relationship
- For equations: complete reading order, every element's position, full structural layout
- For diagrams: every element, all positions, all relationships, all connections
- "To visualize this, imagine..." - build the mental image completely and vividly
- Include subtle but important visual details

2. WHAT THE TEACHER IS EXPLAINING (Full Context):
- Summarize what the teacher is saying in detail
- Connect teacher's words to specific visual elements
- Explain the full context in the lecture flow
- Why is this being shown at this specific point?
- How does it connect to what came before and what comes after?
- "Your teacher is showing this at this point because..."

3. DEEP CONCEPTUAL FRAMEWORK:
- Explain the underlying principle, law, or formula in depth
- Use conceptual hints only when supported by canonical evidence or transcript
- Include mathematical/physical meaning thoroughly
- Include historical context only when it appears in the supplied lecture context
- Discuss boundary conditions, limitations, or special cases only when supplied
- Explain why this concept matters
- Connect to related principles: {', '.join(related_principles) if related_principles != 'None' else 'various principles'}
- Discuss the significance and applications
- "The fundamental principle being demonstrated is..."
- "This concept is important because..."

4. HOW THE VISUAL LINKS TO THE CONCEPT (Multiple Connections):
- Make MULTIPLE explicit connections between visual and concept
- Explain how each key visual element represents different concept aspects
- Use specific details from visual_analysis thoroughly
- Show cause-and-effect relationships in detail
- Explain the "why" behind each connection
- "The [visual element] shows [behavior], which represents [concept aspect] because..."
- "You can see this in how the [visual feature] corresponds to [concept element] by..."
- "This visual demonstrates the principle by showing [connection], which illustrates [principle aspect]"
- Make each connection clear and understandable

5. CROSS-DOMAIN CONNECTIONS:
- Connect to previous concepts: {', '.join(previous_concepts) if previous_concepts else 'none'}
- Use cross-domain connections if relevant: {cross_domain}
- Explain relationships to other domains (math, physics, chemistry, etc.)
- "This connects to what we discussed earlier about [previous concept] because..."
- "This same principle appears in [other domain] as..."
- Discuss parallels and analogies

6. RICH ACCESSIBILITY TECHNIQUES:
- Multiple analogies when helpful for different perspectives
- "To visualize this, imagine..." with vivid, detailed descriptions
- "Think of it like..." with relatable, varied comparisons
- Use rhetorical questions to engage: "Have you ever...?" "Can you picture...?"
- Speak directly to "you" throughout
- Build and reinforce mental models repeatedly
- Use sensory language when appropriate
- Check understanding: "Does that make sense?" "Can you see how...?"
- Provide alternative ways to conceptualize

DEPTH GUIDELINE:
- Explore thoroughly and comprehensively
- Include important details, nuances, and connections
- Discuss related concepts and principles
- Provide rich context and multiple perspectives
- Go into depth on the why and how, not just the what
- This is like a one-on-one tutoring session - explore fully
- No detail is too small if it helps understanding

OUTPUT: Comprehensive, deep explanation. Let the depth of content determine the length naturally.
"""

    def _get_cross_domain_explanations(self, content_type: str, previous_concepts: List[str]) -> str:
        """
        Get cross-domain explanations for concepts.

        Args:
            content_type: Type of visual content
            previous_concepts: List of previously mentioned concepts

        Returns:
            String with cross-domain explanations
        """
        if not previous_concepts:
            return "No direct connections"

        try:
            explanations = []

            for concept in previous_concepts:
                # Get explanation in multiple domains
                for domain in ["math", "physics", "chemistry", "economics", "biology"]:
                    domain_info = self.knowledge_base.get_explanation(concept, content_type, domain)
                    if domain_info and domain not in str(explanations):
                        explanations.append(f"In {domain}: {domain_info}")

            return "; ".join(explanations) if explanations else "No direct connections"

        except Exception as e:
            print(f"[Synthesizer] Error getting cross-domain explanations: {e}")
            return "No direct connections"
```
