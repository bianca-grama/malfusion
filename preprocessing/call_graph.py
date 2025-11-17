import json
import time
import logging
from contextlib import contextmanager
from typing import List, Dict, Set, Tuple, Optional

import networkx as nx
import r2pipe

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@contextmanager
def open_r2(path: str, flags: Optional[list] = None):
    """
    Context manager that opens an r2pipe session and ensures quit() is called.
    """
    r2 = r2pipe.open(path, flags=flags or ["-2"])
    try:
        yield r2
    finally:
        try:
            r2.quit()
        except Exception:
            logger.warning("Failed to quit r2pipe cleanly")


def _run_with_retries(r2, cmd: str, retries: int = 3, delay: float = 1.0) -> str:
    """
    Run r2.cmd(cmd), retrying up to `retries` times on failure.
    """
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            out = r2.cmd(cmd)
            if out is not None:
                return out
        except Exception as e:
            last_exc = e
            logger.warning(f"r2.cmd('{cmd}') failed on attempt {attempt}: {e}")
        time.sleep(delay)
    raise RuntimeError(f"Failed to run `{cmd}` after {retries} retries") from last_exc


class RVA:
    """Represents an RVA string like '0x401000' and its integer value."""
    def __init__(self, rva_str: str):
        if not rva_str.lower().startswith("0x"):
            raise ValueError(f"Invalid RVA: {rva_str}")
        self.value: str = rva_str.lower()
        try:
            self.addr: int = int(self.value[2:], 16)
        except Exception as e:
            raise ValueError(f"Invalid RVA: {rva_str}") from e

    def __str__(self) -> str:
        return f"RVA('{self.value}')"

    def __eq__(self, other) -> bool:
        return isinstance(other, RVA) and self.value == other.value and self.addr == other.addr


class FunctionType:
    SUBROUTINE = "subroutine"
    DLL = "dll"


class CGNode:
    """
    One node in the call graph (a function), holding its label,
    type (DLL vs subroutine), RVA, and outgoing calls.
    """
    def __init__(self, label: str, rva: str):
        self.label: str = label
        self.type: str = FunctionType.DLL if label.startswith("sym.") else FunctionType.SUBROUTINE
        self.rva: RVA = RVA(rva or "0x0")
        self.calls: Dict[str, "CGNode"] = {}

    def add_call_to(self, node: "CGNode") -> None:
        self.calls[node.label] = node

    def get_calls(self) -> List["CGNode"]:
        return list(self.calls.values())

    def __str__(self) -> str:
        return f"CGNode({self.label}, rva={self.rva.value}, type={self.type})"

    __repr__ = __str__


class CallGraph:
    """
    Extracts the call graph of a binary via radare2's `agCj` JSON output.
    """
    def __init__(self, file_path: str, scan: bool = True, verbose: bool = False, restart_r2: bool = False):
        self.file_path: str = file_path
        self.verbose: bool = verbose
        self.nodes: Dict[str, CGNode] = {}
        if scan:
            self.scan(restart_r2=restart_r2)

    def scan(self, restart_r2: bool = False) -> None:
        start = time.time()
        with open_r2(self.file_path, flags=["-2"]) as r2:
            if restart_r2:
                logger.info("Restarting radare2 instance")
            # perform analysis
            _run_with_retries(r2, "aaa")
            # extract call graph JSON
            cg_json = _run_with_retries(r2, "agCj")
        try:
            data = json.loads(cg_json)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse agCj JSON: {e}")
            data = []

        if not isinstance(data, list):
            logger.error("agCj JSON was not a list; got %r", data)
            data = []

        # build nodes & edges
        for entry in data:
            node_id = entry.get("name") or entry.get("offset", "0x0")
            node = self.nodes.setdefault(node_id, CGNode(node_id, entry.get("offset", "0x0")))
            calls = entry.get("calls") or entry.get("imports") or []
            for call in calls:
                if isinstance(call, dict):
                    target = call.get("name") or call.get("offset", "0x0")
                else:
                    target = call
                callee = self.nodes.setdefault(target, CGNode(target, entry.get("offset", "0x0")))
                node.add_call_to(callee)

        logger.info(f"CallGraph scan of {self.file_path!r} took {time.time() - start:.2f}s")

    def get_edges(self) -> Set[Tuple[CGNode, CGNode]]:
        edges = set()
        for n in self.nodes.values():
            for c in n.get_calls():
                edges.add((n, c))
        return edges


def extract_call_graph(file_path: str, restart_r2: bool = False, verbose: bool = False) -> CallGraph:
    return CallGraph(file_path, scan=True, verbose=verbose, restart_r2=restart_r2)


def compute_call_graph_features(cg: CallGraph) -> List[float]:
    """
    Compute eleven graph metrics on the directed call graph:
    [num_nodes, num_edges, density, avg_degree, max_degree,
     avg_betweenness, max_betweenness, avg_closeness,
     avg_clustering, diameter, avg_eigenvector]
    """
    G = nx.DiGraph()
    for node in cg.nodes.values():
        G.add_node(node.label)
    for src, dst in cg.get_edges():
        G.add_edge(src.label, dst.label)

    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G) if n > 1 else 0.0

    out_deg = dict(G.out_degree())
    avg_degree = sum(out_deg.values()) / n if n else 0.0
    max_degree = max(out_deg.values(), default=0)

    try:
        bc = nx.betweenness_centrality(G)
        avg_betw = sum(bc.values()) / n
        max_betw = max(bc.values())
    except Exception:

        avg_betw = max_betw = 0.0

    try:
        cc = nx.closeness_centrality(G)
        avg_clos = sum(cc.values()) / n
    except Exception:
        avg_clos = 0.0

    try:
        UG = G.to_undirected()
        clust = nx.clustering(UG)
        avg_clust = sum(clust.values()) / len(clust) if clust else 0.0
    except Exception:
        avg_clust = 0.0

    try:
        UG = G.to_undirected()
        diameter = nx.diameter(UG) if nx.is_connected(UG) and UG.number_of_nodes() > 0 else 0.0
    except Exception:
        diameter = 0.0

    try:
        eig = nx.eigenvector_centrality(G)
        avg_eig = sum(eig.values()) / n
    except Exception:
        avg_eig = 0.0

    return [
        float(n),
        float(m),
        float(density),
        float(avg_degree),
        float(max_degree),
        float(avg_betw),
        float(max_betw),
        float(avg_clos),
        float(avg_clust),
        float(diameter),
        float(avg_eig),
    ]
