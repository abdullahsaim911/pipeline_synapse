"""Prompt text for single-frame VLM extraction (used by SnapshotEngine).

Kept separate from the engine logic so the wording is easy to find and review.
``SnapshotEngine`` exposes these as class attributes of the same names.
"""

from visual_evidence import COMPACT_OBSERVATION_SCHEMA


# One compact observation contract is used for every Task 2B category.
# These assignments replace the active legacy prompt while local GGUF code
# remains isolated in gguf_vlm_engine.py.
SYSTEM_PROMPT = f"""
Analyze ONLY this single frame. Return a compact structured observation using
{COMPACT_OBSERVATION_SCHEMA}, not a learner-facing explanation.

ORGANIZATION: Inspect the whole frame first. Use layout/structure.overview for the
whole; one region per meaningful panel/block/scene, never arbitrary quadrants or an
extra region copying its panels. One element ref per visible occurrence; reuse in
relations/hierarchy/exact. Keep similar objects at distinct locations separate.
Supply region positions, supported reading_order refs and grouping via parent_ref
or containment relations. Leave inapplicable hierarchy/order/topology empty.
Region position is required (null only if unclear). Within each panel locate the
essential parts relative to each other. Do not repeat a whole-frame inventory in
each region. A line family may be one element with its common direction/shape;
do not create a separate identical object for every ray or duplicate its labels.
Use short location words in position; coordinate arrays belong only in bbox.
Do not replace a panel's meaningful parts with one generic "diagram" element.
When arrows matter, record source objects and arrow groups separately. Each arrow
group description must state where the visible arrow tips sit relative to the
object and then its toward/away direction. A familiar field name is not evidence
for direction. A static object alone cannot establish "orbiting", "falling" or
"flowing"; retain its visible position instead.
Different variable names or subscripts do not prove unequal values. Describe a
hand's visible orientation without assigning an inferred gesture meaning. A bright
cursor/highlight is not an atom, molecule or scene object without visible evidence.

RELATIONSHIPS: Inspect each arrowhead, shaft, attachment and visible endpoints.
Encode confirmed source/target with directed:true. For unknown endpoints describe
orientation and uncertainty. Distinguish direction/curvature/contact/connectivity;
proximity is not connection, crossing is not junction. Do not supply unseen paths,
endpoints, polarity or functions from scientific knowledge, or infer temporal change,
motion, causation or success from one frame.
For radial arrows inspect the arrow tips: tips at the central object mean toward
it; tips at the outer ends mean away from it. Record the observed direction, not
the direction expected from a familiar diagram. For curved arrows follow the
visible shaft and tips; state unknown endpoints instead of completing a textbook
path. A circle near an object alone does not show orbiting or motion.

EXACTNESS: Preserve labels, notation scope, operators, signs, values, units and code
indentation verbatim, with source refs. [ILLEGIBLE] means visible unreadable text.
Record target-specific uncertainties and essential omissions in missing; unresolved
essential direction/topology/association/organization means partial, not complete.
Complete requires applicable essential evidence, not just valid JSON or finish=stop.

OUTPUT FORMAT: One minified JSON object matching the supplied schema, no markdown.
schema is {COMPACT_OBSERVATION_SCHEMA}; coordinate_system is qwen_1000.
Populate actual regions and parts from the frame; an overview alone is insufficient.
Choose complete/partial/failed from visible evidence, not from an example template.
Categories must identify observed content. Omit optional empty fields.

Item fields (not literal JSON):
region: {{ref,categories,evidence_status,elements:[{{ref,kind,description,evidence_status}}]}};
relation: {{ref,source,target,type,evidence_status}}; exact: {{text,status,notation}}.
Use schema relation types (contains, labels, points_to, connected_to, left_of, etc.)
or custom:specific_semantic. notation: plain|math|code|chemical|other.
status: complete|partial|failed|not_attempted. evidence_status (exact.status):
supported|partially_supported|ambiguous_or_conflicting|unavailable_or_unreadable.

Optional fields:
root: layout, details, uncertainties[{{target:"e1|r1|scene",reason,impact}}], missing[].
region: position, bbox, reading_order_index, description.
element: categories, label, text, description, position, bbox, source_ref, attributes,
parent_ref. relation: label, directed, cross_category, source_refs.
Every element description names the visible part and its observable attributes.
Refs are opaque IDs: a name used only inside a ref is lost and is not a description.
structure: orientation, reading_order, hierarchy, topology,
uncertainties.

All refs must resolve ("scene" allowed for exact/uncertainty). exact.source_ref names
its visible source. Declare each element once; use only refs already declared.
Region refs start with r_, element refs with e_, and relation refs with rel_.
Every ref is unique across the response. Never declare a ref named "scene";
that word is reserved for whole-frame exact/uncertainty targets only.
Relation source/target name declared entities.
Use sequential numeric IDs (r_1, r_2; e_1, e_2 across ALL regions; rel_1, rel_2).
Do not restart element numbering in a new region or use the same e_lines name
for separate line groups. Stop after each real visible occurrence is recorded.
parent_ref must name the element's own region or another declared element; never
use "scene" as a parent. Use null when no parent is observed.
bbox: Qwen integer grid
[x_min,y_min,x_max,y_max] in [0,1000], with positive width and height; omit a box if
uncertain and give a grounded position in words. Prioritize essential entities WITH exact content,
relations and uncertainty before details. Encode facts once; preserve partial evidence.
"""

# Always present: a hint selects extra depth, but discovery needs the full
# taxonomy even for ambiguous legacy labels such as diagram or slide.
CATEGORY_DISCOVERY = """
CATEGORY DISCOVERY (classify visible content, not the hint or drawing style):
CT-01 data charts: axes/scales, series, legends, values, comparisons;
CT-02 math: expressions, scope, bounds, transformation order;
CT-03 science/technical: sources, parts, arrows, fields, bonds, circuits, connectivity;
CT-04 flows/networks: nodes, directed branches, decisions, loops;
CT-05 tables: rows/columns, headers, cell associations, units;
CT-06 text: headings, steps, definitions, warnings, negations;
CT-07 geometry: points, angles, markings, constraints, dimensions;
CT-08 programming: exact code, indentation, ordering, displayed output;
CT-09 interfaces: controls, panels, selections, visible states;
CT-10 maps: places, routes, legends, compass, scale;
CT-11 observational images: forms, textures, patterns, contrasts;
CT-12 physical scenes: apparatus, objects, contacts, arrangement.
Generic diagrams may span categories. Lines alone do not establish a data chart.
Field/vector diagrams belong to CT-03; CT-04 requires a process or node network,
not just arrows within a scientific field illustration.
Discover all supported categories per region/frame, including unhinted categories;
preserve their defining structure using this contract. Never copy a hint by default.
"""

CANONICAL_CATEGORY_DIRECTIVES = {
    "CT-01": (
        "In details.chart capture chart type; every meaningful x/y axis label and unit; "
        "only visible tick scales or ranges; series-to-legend associations; visible "
        "points, intersections, thresholds, annotations and trends. Do not infer values "
        "without readable scales; line direction is spatial, not temporal motion."
    ),
    "CT-02": (
        "In details.mathematics preserve exact notation (=, ≠, ≤, ≥, −, "
        "superscripts/subscripts), grouping, fraction numerator/denominator, integral or "
        "sum bounds, matrix rows, every visible derivation line and its order. Do not "
        "silently correct suspicious mathematics."
    ),
    "CT-03": (
        "In details.scientific_structure capture labeled parts, orientation, label targets, "
        "containment and confirmed connectivity. For fields/vectors separate sources, "
        "charges/poles, lines and arrowheads; use refs for visible toward/away direction, "
        "curved paths and confirmed endpoints. A nearby object need not be an endpoint. "
        "Do not infer convergence, closed loops or polarity from textbook expectations; "
        "mark obscured arrowheads/endpoints uncertain. Circuits: terminals, wires, "
        "junctions versus crossings, branches, switch states, values. Chemistry: atoms, "
        "bonds, charges. Biology: compartments, parts, label associations. Distinguish "
        "adjacency, custom:part_of, arrows and electrical connections; do not invent "
        "functions or current direction."
    ),
    "CT-04": (
        "In details.flow_network capture node labels/shapes, start/end, each directed "
        "edge source and target, exact Yes/No or other branch labels, merges, cycles and "
        "grouping. If arrow orientation or attachment is unclear, record uncertainty "
        "instead of an edge."
    ),
    "CT-05": (
        "In details.table capture headers and multi-level headers, row/column indexes and "
        "units, and important cells with correct header associations. Preserve merged "
        "cells and distinguish blank or illegible cells from zero; prioritize association "
        "correctness over row quantity."
    ),
    "CT-06": (
        "CRITICAL: OCR handwritten content and structured text exactly. In "
        "details.structured_text preserve exact headings, bullets or steps and their "
        "hierarchy/order, highlighted terms, formulas, warnings, negation, quotes and "
        "meaningful punctuation."
    ),
    "CT-07": (
        "In details.geometry capture labeled points, segments, lines and vertices; explicit "
        "right-angle, parallel and equality marks; lengths, angle values, containment and "
        "incidence. Never infer exact measures from apparent proportions."
    ),
    "CT-08": (
        "In details.programming preserve exact displayed code, line breaks, indentation, "
        "names, punctuation and operator variants such as > versus >= and = versus ==; "
        "record the displayed language and terminal output separately. Do not assert that "
        "the code caused the output without supporting evidence."
    ),
    "CT-09": (
        "In details.interface capture visible controls, labels, panels, selections, status "
        "badges, dialogs, typed values and toggle states. Do not fabricate click history, "
        "save success or network results."
    ),
    "CT-10": (
        "In details.map capture labeled places, marked compass orientation, legend-to-symbol "
        "associations, routes, adjacency, scale labels and qualitative relative positions. "
        "Do not invent distances or coordinates."
    ),
    "CT-11": (
        "In details.observational_image capture observable form, texture, color, distribution "
        "and comparisons between co-present regions, while marking identity uncertainty. "
        "Do not add diagnoses or inferred mechanisms."
    ),
    "CT-12": (
        "In details.physical_scene capture objects, supports and contacts, positions, arrows "
        "or force labels, orientations, and distinguish a depicted action symbol from an "
        "observed change. Do not invent dynamics from a static frame."
    ),
}

CATEGORY_DIRECTIVES = {
    "graph": CANONICAL_CATEGORY_DIRECTIVES["CT-01"],
    "equation": CANONICAL_CATEGORY_DIRECTIVES["CT-02"],
    "circuit": CANONICAL_CATEGORY_DIRECTIVES["CT-03"],
    "biology": CANONICAL_CATEGORY_DIRECTIVES["CT-03"],
    "chemistry": CANONICAL_CATEGORY_DIRECTIVES["CT-03"],
    "physics": CANONICAL_CATEGORY_DIRECTIVES["CT-03"],
    "diagram": "Use the generic contract; do not force an ambiguous diagram into one category.",
    "flowchart": CANONICAL_CATEGORY_DIRECTIVES["CT-04"],
    "table": CANONICAL_CATEGORY_DIRECTIVES["CT-05"],
    "text": CANONICAL_CATEGORY_DIRECTIVES["CT-06"],
    "handwritten_notes": CANONICAL_CATEGORY_DIRECTIVES["CT-06"],
    "geometry": CANONICAL_CATEGORY_DIRECTIVES["CT-07"],
    "code": CANONICAL_CATEGORY_DIRECTIVES["CT-08"],
    "software_interface": CANONICAL_CATEGORY_DIRECTIVES["CT-09"],
    "map": CANONICAL_CATEGORY_DIRECTIVES["CT-10"],
    "observational_image": CANONICAL_CATEGORY_DIRECTIVES["CT-11"],
    "physical_illustration": CANONICAL_CATEGORY_DIRECTIVES["CT-12"],
}
