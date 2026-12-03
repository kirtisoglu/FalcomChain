"""
Tests for the number of capacity units of an initial plan.

``Partition.from_random_assignment`` derives the number of units from the
total demand ``d`` and the per-unit target ``w`` as ``ceil(d / w)``. A caller
that wants exactly ``k`` units passes ``demand_target = d / k``, and in
floating point ``d / (d / k)`` is sometimes a hair above ``k``: a plain
``math.ceil`` then returns ``k + 1`` and the plan silently gets one unit too
many. ``d = 1_000_056`` with ``k = 201`` is such a pair (the instance
``grid_10000_w5000`` of the paper's experiments).

The tests pin three things: :func:`unit_count` takes the ceiling without
rounding up on floating-point noise; the global start and the zone-wise start
use it; and an explicit ``total_teams`` is honoured by the global start, which
used to ignore it.
"""

import math
import random

import networkx as nx
import pytest

from falcomchain.graph import Graph
from falcomchain.partition import Partition
from falcomchain.partition.assignment import Assignment
from falcomchain.partition.partition import unit_count
from falcomchain.random import set_seed


def plain_ceiling(d, k):
    """What the library computed before: the ceiling of ``d / (d / k)``."""
    return math.ceil(d / (d / k))


# ---------------------------------------------------------------------------
# unit_count
# ---------------------------------------------------------------------------

class TestUnitCount:
    def test_motivating_pair(self):
        d, k = 1_000_056, 201
        assert d / (d / k) > k                      # the rounding that causes the bug
        assert plain_ceiling(d, k) == k + 1
        assert unit_count(d, d / k) == k
        assert unit_count(float(d), d / k) == k

    def test_target_d_over_k_gives_k_units(self):
        rng = random.Random(0)
        pairs = [(rng.randint(10_000, 5_000_000), rng.randint(2, 500)) for _ in range(20_000)]
        # the sample must contain pairs on which the plain ceiling is wrong, or it tests nothing
        assert sum(plain_ceiling(d, k) != k for d, k in pairs) > 100
        assert all(unit_count(d, d / k) == k for d, k in pairs)

    @pytest.mark.parametrize(
        "d, w, expected",
        [
            (9897, 2000, 5),            # grid_100 of the paper
            (39631, 4000, 10),          # grid_400
            (4000, 2000, 2),            # an exact multiple stays where it is
            (4001, 2000, 3),            # one unit of demand more needs another unit
            (4000.5, 2000, 3),
            (4000.0, 2000.0, 2),
            (0.3, 1.0, 1),              # any positive demand gets a unit
            (1e-12, 1.0, 1),
            (0, 5, 0),
            (0.0, 5.0, 0),
        ],
    )
    def test_ceiling_is_kept(self, d, w, expected):
        assert unit_count(d, w) == expected

    def test_integer_arguments_are_exact(self):
        # one demand unit above a multiple of w is a relative excess of 5e-10, inside the float tolerance;
        # with integer arguments no tolerance applies
        assert unit_count(2 * 10**9 + 1, 10**9) == 3
        rng = random.Random(1)
        for _ in range(20_000):
            d, w = rng.randint(1, 5_000_000), rng.randint(1, 50_000)
            assert unit_count(d, w) == -(-d // w)
            assert unit_count(float(d), float(w)) == -(-d // w)


# ---------------------------------------------------------------------------
# Initial plans
# ---------------------------------------------------------------------------

def grid_graph(rows, cols, demands):
    """A grid whose node ``r * cols + c`` has the given integer demand; every node is a candidate site."""
    g = nx.grid_2d_graph(rows, cols)
    g = nx.relabel_nodes(g, {(r, c): r * cols + c for (r, c) in list(g.nodes)})
    for v in g.nodes:
        r, c = divmod(v, cols)
        g.nodes[v].update(demand=int(demands[v]), area=1.0, C_X=float(c), C_Y=float(r),
                          candidate=1, super_candidate=1, boundary_node=False, boundary_perim=0)
    return Graph.from_networkx(g)


def spread(total, n):
    """``n`` integer demands that differ by at most one and sum to ``total``."""
    base, extra = divmod(total, n)
    return [base + (1 if i < extra else 0) for i in range(n)]


def build(seeds=range(20), **kwargs):
    """An initial plan from the first seed on which the recursion closes."""
    Assignment.travel_times = None
    for seed in seeds:
        set_seed(seed)
        try:
            return Partition.from_random_assignment(assignment_class=None, **kwargs)
        except RuntimeError:
            continue
    pytest.fail("no initial plan could be built on any seed")


# total demand and unit count of the test grid: the plain ceiling of d / (d / k) is k + 1
D, K = 1053, 7


class TestInitialPlan:
    def test_the_pair_triggers_the_rounding(self):
        assert plain_ceiling(D, K) == K + 1

    def test_global_start_has_k_units(self):
        graph = grid_graph(6, 6, spread(D, 36))
        partition = build(graph=graph, epsilon=0.3, demand_target=D / K, capacity_level=2)
        assert sum(partition.teams.values()) == K

    def test_global_start_honours_total_teams(self):
        graph = grid_graph(6, 6, spread(D, 36))
        for k in (6, 7, 8):
            partition = build(graph=graph, epsilon=0.3, demand_target=D / k, capacity_level=2, total_teams=k)
            assert sum(partition.teams.values()) == k

    def test_total_teams_must_be_positive(self):
        graph = grid_graph(6, 6, spread(D, 36))
        Assignment.travel_times = None
        with pytest.raises(ValueError):
            Partition.from_random_assignment(graph=graph, epsilon=0.3, demand_target=D / K, assignment_class=None,
                                             capacity_level=2, total_teams=0)

    def test_zone_start_counts_each_zone_exactly(self):
        # two zones of 36 nodes, each with demand D: K units each, not K + 1
        rows, cols = 6, 12
        demands = [0] * (rows * cols)
        zones = {}
        for side in (0, 1):
            nodes = [r * cols + c for r in range(rows) for c in range(side * 6, side * 6 + 6)]
            for v, dem in zip(nodes, spread(D, len(nodes))):
                demands[v] = dem
                zones[v] = side
        graph = grid_graph(rows, cols, demands)
        partition = build(graph=graph, epsilon=0.3, demand_target=D / K, capacity_level=2, super_assignment=zones)
        assert sum(partition.teams.values()) == 2 * K
        assert sorted(partition.super_teams.values()) == [K, K]
