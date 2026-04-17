"""
route_optimizer.py
------------------
Module 3 — Optimal Routing Engine

Builds a weighted directed graph of airport routes and finds the
lowest-risk path between origin and destination using Dijkstra's algorithm.
Risk weights are derived from weather, customs, and airline reliability data.

Usage:
    python src/routing/route_optimizer.py
"""

import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path
import joblib
from typing import Optional

DATA_DIR = Path(__file__).parent.parent.parent / "data"

# ── Static route graph definition ────────────────────────────────────────────
# Each edge = (origin, destination, base_duration_h, base_risk)
ROUTE_EDGES = [
    ("Paris",     "New York",   10.0, 0.15),
    ("Paris",     "São Paulo",  12.0, 0.22),
    ("Paris",     "Toronto",     9.5, 0.14),
    ("London",    "New York",    7.5, 0.12),
    ("London",    "Singapore",  13.0, 0.25),
    ("London",    "Boston",      7.0, 0.13),
    ("Frankfurt", "New York",    9.0, 0.16),
    ("Frankfurt", "Boston",      8.5, 0.15),
    ("Frankfurt", "Chicago",    10.0, 0.17),
    ("Amsterdam", "New York",    8.5, 0.14),
    ("Amsterdam", "Chicago",    10.5, 0.18),
    ("Amsterdam", "Toronto",     8.0, 0.15),
    ("Zurich",    "Tokyo",      13.5, 0.28),
    ("Zurich",    "Singapore",  12.5, 0.24),
    ("Brussels",  "Toronto",     9.0, 0.15),
    ("Milan",     "New York",   10.5, 0.17),
    # Connecting hubs
    ("New York",  "Boston",      1.5, 0.05),
    ("New York",  "Chicago",     2.5, 0.06),
    ("New York",  "Toronto",     1.5, 0.05),
    ("Chicago",   "Toronto",     1.5, 0.05),
    ("Singapore", "Tokyo",       7.0, 0.12),
]


def build_graph(routing_features: Optional[pd.DataFrame] = None) -> nx.DiGraph:
    """
    Constructs a directed graph where edge weights = composite risk score.
    If routing_features is provided, weights are updated with ML-derived risks.
    """
    G = nx.DiGraph()

    for origin, dest, duration, base_risk in ROUTE_EDGES:
        risk = base_risk
        if routing_features is not None:
            # Use average ML risk for this route if available
            mask = (
                (routing_features["origin"] == origin) &
                (routing_features["destination"] == dest)
            )
            if mask.any():
                risk = routing_features.loc[mask, "edge_risk_weight"].mean()

        G.add_edge(
            origin, dest,
            weight=risk,
            duration_h=duration,
            risk=round(risk, 4),
        )

    return G


def find_optimal_routes(
    G: nx.DiGraph,
    origin: str,
    destination: str,
    top_k: int = 3,
) -> list[dict]:
    """
    Returns the top_k lowest-risk paths between origin and destination.
    Uses Dijkstra's algorithm on risk weights.
    """
    if origin not in G.nodes:
        raise ValueError(f"Origin '{origin}' not in graph.")
    if destination not in G.nodes:
        raise ValueError(f"Destination '{destination}' not in graph.")

    # Find all simple paths (up to cutoff hops)
    try:
        all_paths = list(nx.all_simple_paths(G, origin, destination, cutoff=4))
    except nx.NetworkXNoPath:
        return []

    route_options = []
    for path in all_paths:
        total_risk     = 0.0
        total_duration = 0.0
        legs = []
        for i in range(len(path) - 1):
            edge = G[path[i]][path[i + 1]]
            total_risk     += edge["risk"]
            total_duration += edge["duration_h"]
            legs.append(f"{path[i]} → {path[i+1]}")

        # Normalize risk by number of legs (avg risk per leg)
        avg_risk = total_risk / (len(path) - 1)

        route_options.append({
            "path":           " → ".join(path),
            "legs":           legs,
            "n_connections":  len(path) - 2,   # intermediate stops
            "total_duration_h": round(total_duration, 1),
            "total_risk":     round(total_risk, 4),
            "avg_risk":       round(avg_risk, 4),
            "risk_level":     "HIGH" if avg_risk > 0.5 else "MEDIUM" if avg_risk > 0.25 else "LOW",
        })

    # Sort by average risk (primary) then duration (secondary)
    route_options.sort(key=lambda x: (x["avg_risk"], x["total_duration_h"]))

    return route_options[:top_k]


def recommend_route(origin: str, destination: str, routing_features: Optional[pd.DataFrame] = None):
    """
    High-level function: builds graph and returns best route recommendation.
    """
    if routing_features is None:
        path = DATA_DIR / "features_routing.csv"
        if path.exists():
            routing_features = pd.read_csv(path)

    G      = build_graph(routing_features)
    routes = find_optimal_routes(G, origin, destination, top_k=3)

    if not routes:
        return {"error": f"No route found between {origin} and {destination}"}

    best = routes[0]
    return {
        "recommended_route": best,
        "alternatives":      routes[1:],
        "total_options":     len(routes),
    }


def print_route_table(routes: list[dict]):
    """Pretty-prints route comparison table."""
    print(f"\n{'Route':<40} {'Duration':>10} {'Avg Risk':>10} {'Level':>8}")
    print("─" * 72)
    for i, r in enumerate(routes):
        label = "★ BEST" if i == 0 else f"  Alt {i}"
        print(f"{label}  {r['path']:<34} {r['total_duration_h']:>7.1f}h  {r['avg_risk']:>9.4f}  {r['risk_level']:>8}")


if __name__ == "__main__":
    print("Building route graph...")
    routing_features = None
    path = DATA_DIR / "features_routing.csv"
    if path.exists():
        routing_features = pd.read_csv(path)
        print(f"  Using ML risk weights from {len(routing_features):,} historical shipments")

    G = build_graph(routing_features)
    print(f"  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Example route recommendations
    test_routes = [
        ("Paris",     "New York"),
        ("Frankfurt", "Tokyo"),
        ("Amsterdam", "Singapore"),
    ]

    for origin, dest in test_routes:
        print(f"\n── {origin} → {dest} ──")
        try:
            result = recommend_route(origin, dest, routing_features)
            if "error" in result:
                print(f"  {result['error']}")
            else:
                all_routes = [result["recommended_route"]] + result["alternatives"]
                print_route_table(all_routes)
        except Exception as e:
            print(f"  Error: {e}")
