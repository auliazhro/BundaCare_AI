"""The diagram must match the real graph and light up only what ran."""
import xml.etree.ElementTree as ET

import pytest

import app
from frontend.flow import NODE_LABELS, PLACES, edge_paths, flow_svg, path_steps, taken_edges
from frontend.mascot import MASCOTS, mascot
from src.graph import graph

LOW = {"Age": 25, "SystolicBP": 120, "DiastolicBP": 80, "BS": 7.0, "BodyTemp": 98.6, "HeartRate": 80}
HIGH = {**LOW, "Age": 35, "SystolicBP": 160, "DiastolicBP": 100, "BS": 13}


def test_diagram_has_every_node_and_edge_of_the_graph():
    drawn = graph.get_graph()
    real = {(e.source, e.target) for e in drawn.edges if not {e.source, e.target} & {"__start__", "__end__"}}
    revisions = {("safety_check", "clinical_advisor"), ("safety_check", "nutrition_advisor")}

    assert set(PLACES) == set(NODE_LABELS) == set(drawn.nodes) - {"__start__", "__end__"}
    assert set(edge_paths()) == (real - revisions) | {("safety_check", "revisi")}


@pytest.mark.parametrize("vitals, pathway", [(LOW, "routine"), (HIGH, "emergency"), ({**LOW, "HeartRate": 0}, "review")])
def test_only_the_route_of_this_run_is_highlighted(vitals, pathway):
    result = app.run_patient(vitals, use_llm=False)
    trace = result["final_report"]["trace"]
    svg = ET.fromstring(flow_svg(trace, app.node_outputs(result)))

    lit = {g.get("data-node") for g in svg.iter("{http://www.w3.org/2000/svg}g") if "on" in g.get("class").split()}
    assert lit == set(trace) and pathway in lit
    assert set(app.node_details(result)) == lit
    assert taken_edges(trace) <= set(edge_paths())


def test_revision_and_fallback_are_shown():
    advisors = ["clinical_advisor", "nutrition_advisor"]
    trace = ["screening", "classifier", "routine", "retriever", *advisors, "safety_check", *advisors,
             "safety_check", "fallback", "report"]
    edges = taken_edges(trace)
    assert ("safety_check", "revisi") in edges and ("fallback", "report") in edges
    assert ("safety_check", "report") not in edges
    assert path_steps(trace)[4] == "Saran klinis + Saran nutrisi"


@pytest.mark.parametrize("name", MASCOTS)
def test_every_mascot_has_its_images(name):
    markup = mascot(name)
    assert "None" not in markup
    assert ('class="hand"' in markup) == (MASCOTS[name][1] is not None)
