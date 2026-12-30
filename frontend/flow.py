"""The screening graph (src/graph.py) as a wide diagram, with the route of one run highlighted."""
import html

from src.routing import ADVISOR_NODES

NODE_LABELS = {
    "screening": "Skrining data",
    "classifier": "Klasifikasi risiko",
    "review": "Tinjauan manual",
    "emergency": "Rujukan segera",
    "monitoring": "Pemantauan ketat",
    "routine": "Pemantauan rutin",
    "retriever": "Pencari pedoman",
    "clinical_advisor": "Saran klinis",
    "nutrition_advisor": "Saran nutrisi",
    "safety_check": "Pemeriksa keamanan",
    "fallback": "Saran cadangan",
    "report": "Laporan akhir",
}
PATHWAYS = ("emergency", "monitoring", "routine")
PATHWAY_CLASSES = {"emergency": "red", "monitoring": "yellow", "routine": "green", "review": "orange"}

WIDTH, HEIGHT = 132, 64
GAP = (1120 - 7 * WIDTH) / 6
# node -> (column, top, second line)
PLACES = {
    "screening": (0, 100, "Agent 1"),
    "classifier": (1, 100, "Agent 2"),
    "emergency": (2, 20, "risiko tinggi"),
    "monitoring": (2, 100, "risiko sedang"),
    "routine": (2, 180, "risiko rendah"),
    "review": (2, 290, "data salah atau ragu"),
    "retriever": (3, 100, "Agent 4"),
    "clinical_advisor": (4, 56, "Agent 3"),
    "nutrition_advisor": (4, 144, "Agent 5"),
    "safety_check": (5, 100, "Agent 6"),
    "fallback": (5, 214, "bila tetap gagal"),
    "report": (6, 100, "hasil untuk Ibu"),
}


def path_steps(trace: list[str]) -> list[str]:
    """Readable route; the two advisors share a step when they ran in parallel."""
    steps, previous = [], None
    for name in trace:
        if previous in ADVISOR_NODES and name in ADVISOR_NODES:
            steps[-1] += f" + {NODE_LABELS[name]}"
        else:
            steps.append(NODE_LABELS.get(name, name))
        previous = name
    return steps


def left(name: str) -> float:
    return PLACES[name][0] * (WIDTH + GAP)


def right(name: str) -> float:
    return left(name) + WIDTH


def centre(name: str) -> float:
    return left(name) + WIDTH / 2


def middle(name: str) -> float:
    return PLACES[name][1] + HEIGHT / 2


def taken_edges(trace: list[str]) -> set[tuple[str, str]]:
    """Edges this run really used. The advisors run side by side, so neighbours in the trace are not enough."""
    ran = set(trace)
    edges = set()
    if "classifier" in ran:
        edges.add(("screening", "classifier"))
        edges |= {("classifier", name) for name in (*PATHWAYS, "review") if name in ran}
    elif "review" in ran:
        edges.add(("screening", "review"))
    edges |= {(name, "retriever") for name in PATHWAYS if name in ran and "retriever" in ran}
    for advisor in ADVISOR_NODES:
        if advisor in ran:
            edges |= {("retriever", advisor), (advisor, "safety_check")}
    if trace.count("safety_check") > 1:
        edges.add(("safety_check", "revisi"))
    if "fallback" in ran:
        edges |= {("safety_check", "fallback"), ("fallback", "report")}
    elif "safety_check" in ran:
        edges.add(("safety_check", "report"))
    if "review" in ran:
        edges.add(("review", "report"))
    return edges


def edge_paths() -> dict[tuple[str, str], str]:
    turn = GAP / 2
    row = middle("screening")
    paths = {
        ("screening", "classifier"): f"M{right('screening')} {row}H{left('classifier')}",
        ("screening", "review"): f"M{centre('screening')} 164V334H{left('review')}",
        ("classifier", "review"): f"M{right('classifier')} {row}H{right('classifier') + turn}V310H{left('review')}",
        ("safety_check", "report"): f"M{right('safety_check')} {row}H{left('report')}",
        ("safety_check", "revisi"): f"M{centre('safety_check')} 100V24H{centre('clinical_advisor')}V46",
        ("safety_check", "fallback"): f"M{centre('safety_check')} 164V214",
        ("fallback", "report"): f"M{right('fallback')} 246H{centre('report') - 24}V164",
        ("review", "report"): f"M{right('review')} 322H{centre('report') + 24}V164",
    }
    for name in PATHWAYS:
        paths["classifier", name] = (
            f"M{right('classifier')} {row}H{right('classifier') + turn}V{middle(name)}H{left(name)}")
        paths[name, "retriever"] = f"M{right(name)} {middle(name)}H{right(name) + turn}V{row}H{left('retriever')}"
    for name in ADVISOR_NODES:
        paths["retriever", name] = (
            f"M{right('retriever')} {row}H{right('retriever') + turn}V{middle(name)}H{left(name)}")
        paths[name, "safety_check"] = (
            f"M{right(name)} {middle(name)}H{right(name) + turn}V{row}H{left('safety_check')}")
    return paths


def flow_svg(trace: list[str], outputs: dict[str, str]) -> str:
    """`outputs` holds the short third line of a node, e.g. what the agent handed over."""
    order = {name: index for index, name in reversed(list(enumerate(trace)))}  # first time it ran
    taken = taken_edges(trace)
    lines = ""
    for edge, path in sorted(edge_paths().items(), key=lambda item: item[0] in taken):  # taken ones on top
        on = edge in taken
        delay = order.get(edge[1], len(trace)) if on else 0
        lines += (
            f'<path class="edge{" on" if on else ""}" style="--i:{delay}" d="{path}" '
            f'marker-end="url(#{"tip-on" if on else "tip"})"/>'
        )
    nodes = ""
    for name, (_, top, detail) in PLACES.items():
        ran = name in order
        texts = [NODE_LABELS[name], detail] + ([outputs[name]] if ran and outputs.get(name) else [])
        first = top + HEIGHT / 2 - (len(texts) - 1) * 8 + 4
        rows = "".join(
            f'<text x="{centre(name):.1f}" y="{first + i * 16:.0f}"{" class=name" if i == 0 else ""}>{html.escape(text)}</text>'
            .replace("class=name", 'class="name"')
            for i, text in enumerate(texts)
        )
        state = f"on {PATHWAY_CLASSES.get(name, '')}".strip() if ran else ""
        nodes += (
            f'<g class="node {state}" data-node="{name}" style="--i:{order.get(name, 0)}">'
            f'<rect x="{left(name):.1f}" y="{top}" width="{WIDTH}" height="{HEIGHT}" rx="10"/>{rows}</g>'
        )
    group = left("clinical_advisor") - 8
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 0 1124 360"><defs>'
        '<marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse"'
        ' orient="auto"><path d="M0 0L8 4L0 8Z" fill="#CDBBC3"/></marker>'
        '<marker id="tip-on" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="10" markerHeight="10" markerUnits="userSpaceOnUse"'
        ' orient="auto"><path d="M0 0L8 4L0 8Z" fill="#9D2F55"/></marker></defs>'
        f'<rect class="group" x="{group:.1f}" y="46" width="{WIDTH + 16}" height="172" rx="14"/>{lines}{nodes}'
        f'<text class="note" x="{centre("clinical_advisor") + 8:.0f}" y="15">revisi bila belum aman</text>'
        f'<text class="note" x="{group:.0f}" y="234">bekerja bersamaan</text></svg>'
    )
