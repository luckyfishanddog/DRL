from __future__ import annotations


def test_neighbor_constraints_tcp_whole_regions_and_inherited_atomic_qualification():
    from mrta_reference.model import ScientificConfig,TCP_SCIENTIFIC_CONFIG_V1,ParentWeld
    from mrta_reference.fixed_taskset import generate_taskset
    c=TCP_SCIENTIFIC_CONFIG_V1
    assert c.delta_y==1. and c.by==(5.,7.) and ScientificConfig().delta_y==.5
    for name,low,high,owners in (('lower',4.,6.,(2,3)),('upper',6.,8.,(0,1)),('shared',5.,7.,(0,1,2,3))):
        ts=generate_taskset((ParentWeld(name,(2.,low),(2.,high)),),c)
        assert ts.statistics['y_split_count']==0
        assert all(task.eligible_robots==owners for task in ts.tasks)
    ts=generate_taskset((ParentWeld('cross',(2.,2.),(2.,10.)),),c)
    assert ts.statistics['y_split_count']==1
    assert {task.eligible_robots for task in ts.tasks}=={(0,1),(2,3)}
    assert all(task.eligible_robots==((2,3) if task.u_end<=.5 else (0,1)) for task in ts.tasks)


def test_fixed_euclidean_strict_lengths_and_conservation():
    import math
    import pytest
    from mrta_reference.fixed_taskset import generate_taskset, long_segment_count
    from mrta_reference.model import ParentWeld
    for length, n in ((4.8,1),(5.,1),(5.1,5),(6.,5),(6.6,6),(10.2,10)):
        assert long_segment_count(length) == n
        ts = generate_taskset((ParentWeld('p',(0.,9.),(length,9.)),))
        assert len(ts.tasks) == n
        assert sum(t.length for t in ts.tasks) == pytest.approx(length)
        if n > 1:
            assert all(t.length > 1. for t in ts.tasks)
    ts = generate_taskset((ParentWeld('diag',(0.,6.6),(4.,10.6)),))
    assert len(ts.tasks) == 5  # Euclidean >5, X projection only 4.
    assert sum(t.length for t in ts.tasks) == pytest.approx(math.sqrt(32.))
    upper = generate_taskset((ParentWeld('upper',(0.,5.5),(12.,7.5)),))
    assert any(max(t.start[1],t.end[1]) < 6.5 for t in upper.tasks)
    assert all(t.eligible_robots == (0,1) for t in upper.tasks)


def test_fixed_y_maximin_double_threshold_and_both_rails():
    import pytest
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import ParentWeld, ScientificConfig
    ts = generate_taskset((ParentWeld('preferred',(2.,3.),(2.,8.)),
                           ParentWeld('relaxed',(3.,5.4),(3.,6.6)),
                           ParentWeld('both',(1.,5.6),(3.,6.4)),
                           ParentWeld('reachable',(6.,6.),(6.,9.))))
    assert ts.statistics['y_split_count'] == 2
    assert ts.statistics['y_strict_1m_count'] == 1
    assert ts.statistics['y_relaxed_0_5m_count'] == 1
    for p in ('preferred','relaxed'):
        children = [t for t in ts.tasks if t.source_parent_id == p]
        assert len(children) == 2
        assert children[0].u_end == pytest.approx(.5 if p == 'relaxed' else .5)
        assert 5.5 <= children[0].end[1] <= 6.5
        assert min(t.length for t in children) > (.5 if p == 'relaxed' else 1.)
    assert next(t for t in ts.tasks if t.source_parent_id == 'both').eligible_robots == (0,1,2,3)
    assert len([t for t in ts.tasks if t.source_parent_id == 'reachable']) == 1
    with pytest.raises(ValueError, match='impossible.*start='):
        generate_taskset((ParentWeld('impossible',(1.,5.98),(1.,6.02)),),ScientificConfig(delta_y=.01))


def test_fixed_merges_owned_runs_before_ordering_and_coordination_counts_setup_once():
    import pytest
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import ParentWeld, ScientificConfig, OperationKind
    from mrta_reference.solution import canonicalize, block_map
    from mrta_reference.scheduler import native_schedule
    from mrta_reference.scope import FORMAL_SCOPE_V2
    c = ScientificConfig()
    ts = generate_taskset((ParentWeld('p',(0.,9.),(6.6,9.)),ParentWeld('q',(9.,9.),(10.,9.))))
    ids = [t.task_id for t in ts.tasks if t.source_parent_id == 'p']
    # Deliberately separate all sibling atoms in the provisional ordering.
    s = canonicalize(ts.parents,ts.patterns,{0:(ids[0],'q::seg_000',*ids[1:])},c,scope=FORMAL_SCOPE_V2)
    assert s.routes[0].block_ids == ('p::job_000_006','q::seg_000')
    blocks = block_map(s,c,scope=FORMAL_SCOPE_V2)
    assert blocks['p::job_000_006'].length == pytest.approx(6.6)
    result = native_schedule(s,c,scope=FORMAL_SCOPE_V2,orientations={0:(0,0),1:(),2:(),3:()})
    assert result.feasible
    assert sum(o.kind is OperationKind.SETUP for o in result.operations) == 2
    assert sum(o.kind is OperationKind.POST for o in result.operations) == 2
    assert result.cmax == pytest.approx(c.process_time(6.6)+c.process_time(1.)+2.4/c.empty_speed)
    s = canonicalize(ts.parents,ts.patterns,{0:(ids[0],*ids[2:],'q::seg_000'),1:(ids[1],)},c)
    assert s.routes[0].block_ids[:2] == (ids[0],'p::job_002_006')
    with pytest.raises(ValueError,match='more than once'):
        canonicalize(ts.parents,ts.patterns,{0:(*ids,'q::seg_000',ids[0])},c)
    with pytest.raises(ValueError,match='missing fixed atom'):
        canonicalize(ts.parents,ts.patterns,{0:(*ids[:-1],'q::seg_000')},c)
    with pytest.raises(ValueError,match='ineligible'):
        canonicalize(ts.parents,ts.patterns,{2:(*ids,'q::seg_000')},c)


def test_formal_scope_hash_separates_f1_f4_from_numeric_config():
    from dataclasses import FrozenInstanceError, replace
    import hashlib
    import pytest
    from mrta_reference.model import (
        ACTIVE_FORMAL_SCOPE,
        FORMAL_SCOPE_V1,
        FORMAL_SCOPE_V1_1,
        FORMAL_SCOPE_V2,
        FormalScope,
        ScientificConfig,
        RunScientificIdentity,
    )
    from mrta_reference.provenance import SourceProvenance
    scope = FORMAL_SCOPE_V1
    assert scope.reference_scheduler_policy_id == 'NATIVE_PRIORITY_FOUR_ROBOTS'
    assert len({FORMAL_SCOPE_V1.scope_hash,FORMAL_SCOPE_V1_1.scope_hash,FORMAL_SCOPE_V2.scope_hash}) == 3
    assert scope.scope_hash == FormalScope().scope_hash
    assert scope.scope_hash == hashlib.sha256(scope.canonical_json.encode()).hexdigest()
    for change in (
        {"optional_x_split_policy": "INCLUDED"}, {"pattern_domain": ("WHOLE",)},
        {"terminal_policy": "OCCUPY_TO_CMAX"}, {"empty_route_policy": "PARK"},
        {"initial_deployment_policy": "PAID"},
        {"reference_scheduler_policy_id": "OTHER"},
    ):
        mutated = replace(scope, **change)
        assert mutated.scope_hash != scope.scope_hash
        with pytest.raises(ValueError, match="unsupported"):
            mutated.validate_implemented()
    with pytest.raises(FrozenInstanceError):
        scope.terminal_policy = 'OTHER'
    assert ACTIVE_FORMAL_SCOPE is FORMAL_SCOPE_V2
    assert FORMAL_SCOPE_V1_1.scope_hash != FORMAL_SCOPE_V1.scope_hash
    assert not any('budget' in name or 'recovery' in name for name in scope.__dataclass_fields__)
    for field in (
        "pattern_domain",
        "optional_x_split_policy",
        "y_split_rule_id",
        "max_split_per_parent",
        "terminal_policy",
        "empty_route_policy",
        "initial_deployment_policy",
        "open_route_policy_id",
        "objective_policy_id",
        "certifier_policy_id",
        "interference_policy_id",
    ):
        assert getattr(FORMAL_SCOPE_V1_1, field) == getattr(FORMAL_SCOPE_V1, field)
    FORMAL_SCOPE_V1.validate_implemented()
    FORMAL_SCOPE_V1_1.validate_implemented()
    FORMAL_SCOPE_V2.validate_implemented()
    for field in (
        "x_split_rule_id",
        "x_split_assignment_policy_id",
        "x_split_processing_policy_id",
        "x_split_shared_point_policy_id",
        "combined_xy_split_policy_id",
    ):
        assert getattr(FORMAL_SCOPE_V1, field) is None
        assert getattr(FORMAL_SCOPE_V1_1, field) is None
        assert getattr(FORMAL_SCOPE_V2, field) is not None
    first = RunScientificIdentity.from_scope(
        scope, ScientificConfig(),
        SourceProvenance("luckyfishanddog/DRL", "commit-a", "tree-a", False, True),
    )
    second = RunScientificIdentity.from_scope(
        scope, ScientificConfig(weld_speed=0.02),
        SourceProvenance("luckyfishanddog/DRL", "commit-b", "tree-b", True, False),
    )
    assert first.scope_hash == second.scope_hash
    assert first.scientific_config_hash != second.scientific_config_hash
    assert first.repository_id == "luckyfishanddog/DRL"
    assert first.source_tree_hash == "tree-a" and first.commit_verified


def test_v2_shared_catalog_is_deterministic_finite_and_mandatory_y_closed():
    from mrta_reference.geometry import (
        build_legal_pattern_catalog,
        pattern_catalog_hash,
    )
    from mrta_reference.model import (
        FORMAL_SCOPE_V2,
        ParentWeld,
        ScientificConfig,
        SplitKind,
    )

    config = ScientificConfig()
    parents = (
        ParentWeld("short", (1.0, 8.0), (2.0, 8.0)),
        ParentWeld("vertical", (4.0, 8.0), (4.0, 9.0)),
        ParentWeld("mandatory", (3.0, 2.0), (3.5, 10.0)),
    )
    first = build_legal_pattern_catalog(parents, config, FORMAL_SCOPE_V2)
    second = build_legal_pattern_catalog(tuple(reversed(parents)), config, FORMAL_SCOPE_V2)
    assert first == second
    assert pattern_catalog_hash(parents, config, FORMAL_SCOPE_V2) == pattern_catalog_hash(
        tuple(reversed(parents)), config, FORMAL_SCOPE_V2
    )
    short_x = [item for item in first["short"] if item.kind is SplitKind.X_SPLIT]
    assert short_x
    assert {item.point_id for item in short_x} <= {
        "BX_OUTER_LOWER", "BX_CENTER", "BX_OUTER_UPPER", "MIDPOINT"
    }
    assert not any(item.kind is SplitKind.X_SPLIT for item in first["vertical"])
    assert first["mandatory"]
    assert all(item.kind is SplitKind.Y_SPLIT for item in first["mandatory"])
    assert all(item.mandatory for item in first["mandatory"])


def _git(cwd, *args):
    import subprocess
    return subprocess.run(
        ("git", *args), cwd=cwd, text=True, capture_output=True, check=True
    ).stdout.strip()


def _make_git_project(path, remote):
    (path / "src").mkdir(parents=True)
    (path / "src" / "model.py").write_text("VALUE = 1\n", encoding="utf-8")
    (path / "pyproject.toml").write_text("[project]\nname='fixture'\nversion='0'\n", encoding="utf-8")
    _git(path, "init")
    _git(path, "config", "user.email", "test@example.invalid")
    _git(path, "config", "user.name", "Test")
    _git(path, "add", ".")
    _git(path, "commit", "-m", "fixture")
    _git(path, "remote", "add", "origin", remote)
    return _git(path, "rev-parse", "HEAD")


def test_source_provenance_rejects_nested_outer_git_and_allows_explicit_development(tmp_path):
    import pytest
    from mrta_reference.provenance import SourceProvenanceError, resolve_source_provenance
    outer = tmp_path / "outer"
    project = outer / "DRL"
    commit = _make_git_project(outer, "https://github.com/luckyfishanddog/DRL.git")
    (project / "src").mkdir(parents=True)
    (project / "src" / "model.py").write_text("VALUE = 1\n", encoding="utf-8")
    (project / "pyproject.toml").write_text("[project]\nname='nested'\nversion='0'\n", encoding="utf-8")
    with pytest.raises(SourceProvenanceError, match="git root"):
        resolve_source_provenance(project)
    unverified = resolve_source_provenance(
        project, source_commit=commit, allow_unverified_source=True
    )
    assert not unverified.commit_verified
    assert unverified.repository_id == "luckyfishanddog/DRL"
    with pytest.raises(SourceProvenanceError, match="verified"):
        unverified.require_formal_result()


def test_source_provenance_auto_verifies_matching_root_and_rejects_wrong_remote(tmp_path):
    import pytest
    from mrta_reference.provenance import SourceProvenanceError, resolve_source_provenance
    matching = tmp_path / "matching"
    commit = _make_git_project(matching, "git@github.com:luckyfishanddog/DRL.git")
    provenance = resolve_source_provenance(matching)
    assert provenance.commit_verified and not provenance.worktree_dirty
    assert provenance.source_commit == commit
    provenance.require_formal_result()
    wrong = tmp_path / "wrong"
    _make_git_project(wrong, "https://github.com/luckyfishanddog/MRTA.git")
    with pytest.raises(SourceProvenanceError, match="no remote"):
        resolve_source_provenance(wrong)


def test_source_tree_hash_is_stable_sensitive_and_ignores_cache(tmp_path):
    from mrta_reference.provenance import compute_source_tree_hash
    root = tmp_path / "tree"
    (root / "src" / "pkg").mkdir(parents=True)
    source = root / "src" / "pkg" / "module.py"
    source.write_bytes(b"VALUE = 1\n")
    (root / "pyproject.toml").write_bytes(b"[project]\nname='tree'\n")
    first = compute_source_tree_hash(root)
    assert first == compute_source_tree_hash(root)
    cache = root / "src" / "pkg" / "__pycache__"
    cache.mkdir()
    (cache / "module.cpython-311.pyc").write_bytes(b"generated")
    assert compute_source_tree_hash(root) == first
    source.write_bytes(b"VALUE = 2\n")
    assert compute_source_tree_hash(root) != first

import itertools
import math
import random
from dataclasses import replace

import pytest

from mrta_reference.geometry import (
    blocks_for_pattern,
    frozen_handover_centers,
    generate_x_split_patterns,
    generate_y_split_patterns,
    optimize_directions,
    whole_eligible_rails,
    x_split_relation,
    x_split_geometry_metadata,
)
from mrta_reference.model import (
    ParentWeld,
    Rail,
    ScientificAmbiguityError,
    ScientificConfig,
    SplitKind,
    SplitPattern,
    WeldingBlock,
)


CONFIG = ScientificConfig()


def test_scientific_defaults_and_whole_eligibility() -> None:
    assert CONFIG.workspace_x == (0.0, 20.0)
    assert CONFIG.workspace_y == (0.0, 12.0)
    assert CONFIG.weld_speed == 0.0108
    assert CONFIG.empty_speed == 0.20
    assert CONFIG.t_pre == 20.0
    assert CONFIG.t_post == 30.0
    assert CONFIG.by == (5.5, 6.5)
    assert CONFIG.delta_x == CONFIG.delta_y == 0.5
    assert CONFIG.min_child_length == 0.5
    assert CONFIG.interference_dx == CONFIG.interference_dy == 0.5
    assert whole_eligible_rails((0, 6.0), (2, 6.1), CONFIG) == frozenset((Rail.UPPER, Rail.LOWER))
    assert whole_eligible_rails((0, 7.0), (2, 8.0), CONFIG) == frozenset((Rail.UPPER,))
    assert whole_eligible_rails((0, 4.0), (2, 5.0), CONFIG) == frozenset((Rail.LOWER,))
    assert whole_eligible_rails((0, 5.0), (2, 7.0), CONFIG) == frozenset()


def test_scientific_config_serialization_and_hash_are_value_only_and_stable() -> None:
    same = ScientificConfig()
    changed = replace(CONFIG, t_pre=CONFIG.t_pre + 1.0)
    assert same.canonical_json == CONFIG.canonical_json
    assert same.scientific_hash == CONFIG.scientific_hash
    assert changed.scientific_hash != CONFIG.scientific_hash
    assert len(CONFIG.scientific_hash) == 64
    assert "timestamp" not in CONFIG.canonical_json
    assert "machine" not in CONFIG.canonical_json


def test_y_candidates_are_only_boundaries_center_midpoint_and_deterministically_deduplicated() -> None:
    parent = ParentWeld("cross", (1.0, 5.0), (1.0, 7.0))
    candidates = generate_y_split_patterns(parent, CONFIG)
    assert [candidate.point_id for candidate in candidates] == ["BY_OUTER_LOWER", "BY_CENTER", "BY_OUTER_UPPER"]
    assert [candidate.t for candidate in candidates] == pytest.approx([0.25, 0.5, 0.75])
    assert all(candidate.mandatory for candidate in candidates)
    assert candidates == generate_y_split_patterns(parent, CONFIG)
    # The geometric midpoint duplicates BY_CENTER here and is deterministically removed.
    assert "MIDPOINT" not in {candidate.point_id for candidate in candidates}

    with pytest.raises(ValueError, match="deterministic legal candidates"):
        blocks_for_pattern(
            parent,
            SplitPattern("cross", SplitKind.Y_SPLIT, 0.5, "wrong-id"),
            CONFIG,
        )


def test_split_length_conservation_and_lmin_validation() -> None:
    parent = ParentWeld("p", (0.0, 8.0), (1.0, 8.0))
    pattern = SplitPattern("p", SplitKind.X_SPLIT, 0.5, "given-x", rail=Rail.UPPER)
    blocks = blocks_for_pattern(parent, pattern, CONFIG)
    assert len(blocks) == 2
    assert sum(block.length for block in blocks) == pytest.approx(parent.length)
    assert min(block.length for block in blocks) >= CONFIG.min_child_length
    with pytest.raises(ValueError, match="Lmin"):
        blocks_for_pattern(parent, SplitPattern("p", SplitKind.X_SPLIT, 0.499, "short", rail=Rail.UPPER), CONFIG)

    exactly = blocks_for_pattern(
        parent, SplitPattern("p", SplitKind.X_SPLIT, 0.5, "exact-lmin", rail=Rail.UPPER), CONFIG
    )
    assert exactly[0].length == pytest.approx(CONFIG.min_child_length)
    with pytest.raises(ValueError, match="Lmin"):
        blocks_for_pattern(
            parent,
            SplitPattern(
                "p",
                SplitKind.X_SPLIT,
                CONFIG.min_child_length - 2.0 * CONFIG.numeric_epsilon,
                "just-below-lmin",
                rail=Rail.UPPER,
            ),
            CONFIG,
        )


def test_zero_and_near_zero_parent_lengths_are_handled_numerically() -> None:
    with pytest.raises(ValueError, match="positive length"):
        ParentWeld("zero", (1.0, 1.0), (1.0, 1.0))
    near_zero = ParentWeld("near-zero", (1.0, 1.0), (1.0 + 1.0e-12, 1.0))
    with pytest.raises(ValueError, match="Lmin"):
        blocks_for_pattern(
            near_zero,
            SplitPattern("near-zero", SplitKind.X_SPLIT, 0.5, "mid", rail=Rail.LOWER),
            CONFIG,
        )


def test_x_split_given_point_relation_and_explicit_rail_enumeration() -> None:
    parent = ParentWeld("x", (0.0, 8.0), (4.0, 8.0))
    pattern = SplitPattern("x", SplitKind.X_SPLIT, 0.75, "caller-supplied", rail=Rail.UPPER)
    blocks = blocks_for_pattern(parent, pattern, CONFIG)
    assert blocks[0].end == (3.0, 8.0)
    assert x_split_relation(blocks[0].end, 3.1, CONFIG) == "IN_BX"
    assert x_split_relation((2.0, 8.0), 3.1, CONFIG) == "LEFT_OF_BX"
    with pytest.raises(ScientificAmbiguityError, match="explicit rail"):
        generate_x_split_patterns(parent, 3.1, CONFIG)
    supplied = generate_x_split_patterns(
        parent,
        3.1,
        CONFIG,
        provider=lambda *_: ((0.75, "caller-supplied"),),
    )
    assert supplied == (pattern,)


def test_finite_x_candidates_are_deterministic_geometry_only_and_deduplicated() -> None:
    parent = ParentWeld("finite-x", (1.0, 8.0), (5.0, 8.0))
    first = generate_x_split_patterns(parent, 3.0, CONFIG, rail=Rail.UPPER)
    second = generate_x_split_patterns(parent, 3.0, CONFIG, rail=Rail.UPPER)
    assert first == second
    assert [item.point_id for item in first] == ["BX_OUTER_LOWER", "BX_CENTER", "BX_OUTER_UPPER"]
    assert [item.t for item in first] == pytest.approx([0.375, 0.5, 0.625])
    assert all(item.rail is Rail.UPPER for item in first)
    assert all(parent.point(item.t)[0] != 10.0 for item in first if item.t is not None)


def test_x_candidate_filter_has_no_wait_input_and_rejects_no_span_and_short_children() -> None:
    vertical = ParentWeld("vertical", (2.0, 7.0), (2.0, 9.0))
    assert generate_x_split_patterns(vertical, 2.0, CONFIG, rail=Rail.UPPER) == ()
    short = ParentWeld("short", (0.0, 8.0), (0.3, 8.0))
    assert generate_x_split_patterns(short, 0.15, CONFIG, rail=Rail.UPPER) == ()


def test_x_blocks_use_spatial_left_right_identity_for_reversed_parent() -> None:
    parent = ParentWeld("reverse", (5.0, 8.0), (1.0, 8.0))
    pattern = generate_x_split_patterns(parent, 3.0, CONFIG, rail=Rail.UPPER)[1]
    left, right = blocks_for_pattern(parent, pattern, CONFIG)
    assert left.block_id.endswith("::0")
    assert right.block_id.endswith("::1")
    assert sum(left.start[0:1] + left.end[0:1]) / 2.0 < sum(right.start[0:1] + right.end[0:1]) / 2.0
    assert left.u_start > right.u_start


def test_static_x_geometry_metadata_counts_unique_parents_and_candidate_sources() -> None:
    parents = (
        ParentWeld("upper", (0.0, 8.0), (4.0, 8.0)),
        ParentWeld("lower", (0.0, 2.0), (2.0, 2.0)),
        ParentWeld("vertical", (7.0, 8.0), (7.0, 10.0)),
    )
    metadata = x_split_geometry_metadata(parents, CONFIG)
    assert metadata["x_splittable_parent_count"] == 2
    assert metadata["x_split_pattern_count"] >= 4
    assert 0.0 < metadata["x_splittable_process_share"] < 1.0
    assert metadata["max_x_span"] == pytest.approx(4.0)
    assert metadata["mean_x_span"] == pytest.approx(3.0)
    assert sum(metadata["x_split_source_counts"].values()) == metadata["x_split_pattern_count"]


def test_weighted_median_is_leftmost_deterministic_and_clipped() -> None:
    parents = (
        ParentWeld("a", (-2.0, 8.0), (2.0, 8.0)),  # midpoint 0 -> clipped 0.2
        ParentWeld("b", (9.0, 8.0), (11.0, 8.0)),
        ParentWeld("c", (9.0, 4.0), (11.0, 4.0)),
    )
    up, low = frozen_handover_centers(parents, CONFIG)
    assert up == 0.5  # leftmost weighted median clipped to the new window
    assert low == 10.0
    assert (up, low) == frozen_handover_centers(tuple(reversed(parents)), CONFIG)
    assert frozen_handover_centers((ParentWeld("only-up", (2, 8), (3, 8)),), CONFIG)[1] == 10.0


def _brute_force(blocks: tuple[WeldingBlock, ...]):
    choices = []
    for vector in itertools.product((0, 1), repeat=len(blocks)):
        cost = 0.0
        for index in range(1, len(blocks)):
            previous_end = blocks[index - 1].end if vector[index - 1] == 0 else blocks[index - 1].start
            current_start = blocks[index].start if vector[index] == 0 else blocks[index].end
            cost += math.dist(previous_end, current_start) / CONFIG.empty_speed
        choices.append((cost, vector))
    return min(choices, key=lambda item: (item[0], item[1]))


@pytest.mark.parametrize("count", range(1, 9))
def test_direction_dp_matches_exhaustive_2_to_m(count: int) -> None:
    rng = random.Random(9182 + count)
    blocks = tuple(
        WeldingBlock(
            f"p{index}",
            f"p{index}::whole",
            0.0,
            1.0,
            (rng.uniform(0, 20), rng.uniform(0, 12)),
            (rng.uniform(0, 20), rng.uniform(0, 12)),
        )
        for index in range(count)
    )
    expected_cost, expected_vector = _brute_force(blocks)
    actual = optimize_directions(blocks, CONFIG)
    assert actual.empty_travel_time == pytest.approx(expected_cost, abs=1.0e-12)
    assert actual.orientations == expected_vector


def test_direction_dp_is_open_route_and_tie_breaks_forward() -> None:
    block = WeldingBlock("p", "p::whole", 0.0, 1.0, (19.0, 10.0), (20.0, 10.0))
    result = optimize_directions((block,), CONFIG)
    assert result.empty_travel_time == 0.0
    assert result.orientations == (0,)


def test_direction_dp_exact_ties_reversed_geometry_and_zero_transition() -> None:
    first = WeldingBlock("a", "a::whole", 0.0, 1.0, (0.0, 0.0), (1.0, 0.0))
    second = WeldingBlock("b", "b::whole", 0.0, 1.0, (1.0, 0.0), (0.0, 0.0))
    result = optimize_directions((first, second), CONFIG)
    expected_cost, expected_vector = _brute_force((first, second))
    assert result.empty_travel_time == pytest.approx(0.0)
    assert result.empty_travel_time == pytest.approx(expected_cost)
    assert result.orientations == expected_vector == (0, 0)


@pytest.mark.parametrize('axis', ('Y','X'))
def test_range_05_removes_legacy_inner_cuts_but_keeps_center(axis):
    old=ScientificConfig(delta_x=.2,delta_y=.2)
    parent=ParentWeld('p',(1.,5.),(1.,7.)) if axis=='Y' else ParentWeld('p',(1.,8.),(5.,8.))
    generate=(lambda cfg:generate_y_split_patterns(parent,cfg)) if axis=='Y' else (lambda cfg:generate_x_split_patterns(parent,3.,cfg,rail=Rail.UPPER))
    earlier=generate(old);current=generate(CONFIG)
    center=next(p for p in earlier if p.point_id.endswith('_CENTER'))
    assert any(center.point_id==q.point_id and center.t==pytest.approx(q.t) for q in current)
    for p in earlier:
        if p.point_id.endswith(('_LOWER','_UPPER')):
            assert not any(p.t==pytest.approx(q.t) for q in current)
    assert len(current)==3
    assert len({p.point_id for p in current})==len(current)
    assert len({round(p.t,10) for p in current})==len(current)


def test_y_whole_eligibility_and_mandatory_change_with_task_coverage():
    from mrta_reference.geometry import build_legal_pattern_catalog,robot_is_eligible
    from mrta_reference.scope import FORMAL_SCOPE_V2
    old=ScientificConfig(delta_x=.2,delta_y=.2)
    overlap=ParentWeld('overlap',(1.,5.6),(2.,6.4))
    crossing=ParentWeld('crossing',(4.,5.4),(5.,6.6))
    assert not whole_eligible_rails(overlap.start,overlap.end,old)
    assert whole_eligible_rails(overlap.start,overlap.end,CONFIG)==frozenset((Rail.UPPER,Rail.LOWER))
    assert all(p.mandatory for p in generate_y_split_patterns(overlap,old))
    assert not any(p.mandatory for p in generate_y_split_patterns(overlap,CONFIG))
    catalog=build_legal_pattern_catalog((overlap,crossing),CONFIG,FORMAL_SCOPE_V2)
    assert any(p.kind is SplitKind.WHOLE for p in catalog['overlap'])
    assert all(p.kind is SplitKind.Y_SPLIT and p.mandatory for p in catalog['crossing'])
    for parent in (overlap,crossing):
        for pattern in generate_y_split_patterns(parent,CONFIG):
            lower,upper=blocks_for_pattern(parent,pattern,CONFIG)
            assert robot_is_eligible(lower,2,CONFIG) and robot_is_eligible(upper,0,CONFIG)


@pytest.mark.parametrize('length,allowed', ((.998,False),(1.,True)))
def test_y_exact_euclidean_child_minimum(length,allowed):
    parent=ParentWeld('p',(1.,6.-length/2),(1.,6.+length/2))
    patterns=generate_y_split_patterns(parent,CONFIG)
    assert bool(patterns)==allowed
    if allowed:
        assert len(patterns)==1
        assert [b.length for b in blocks_for_pattern(parent,patterns[0],CONFIG)]==pytest.approx([.5,.5])


def test_oblique_cut_uses_euclidean_length_not_axis_projection():
    y=ParentWeld('y',(1.,5.45),(2.,5.55))
    cut=next(p for p in generate_y_split_patterns(y,CONFIG) if p.point_id=='BY_OUTER_LOWER')
    assert min(b.length for b in blocks_for_pattern(y,cut,CONFIG))>.5
    x=ParentWeld('x',(2.,7.),(2.1,8.))
    patterns=generate_x_split_patterns(x,2.05,CONFIG,rail=Rail.UPPER)
    assert patterns and min(b.length for b in blocks_for_pattern(x,patterns[0],CONFIG))>.5


def test_x_endpoints_vertical_and_short_children_filtered_at_05():
    assert not generate_x_split_patterns(ParentWeld('v',(3.,7.),(3.,9.)),3.,CONFIG,rail=Rail.UPPER)
    parent=ParentWeld('p',(2.5,8.),(3.5,8.))
    points=[parent.point(p.t)[0] for p in generate_x_split_patterns(parent,3.,CONFIG,rail=Rail.UPPER)]
    assert points==pytest.approx([3.])
    for length,allowed in ((.8,False),(.998,False),(1.,True)):
        short=ParentWeld('short',(3.-length/2,8.),(3.+length/2,8.))
        cuts=generate_x_split_patterns(short,3.,CONFIG,rail=Rail.UPPER)
        assert bool(cuts)==allowed


def test_short_whole_and_mandatory_y_without_legal_cut():
    from mrta_reference.geometry import build_legal_pattern_catalog
    from mrta_reference.scope import FORMAL_SCOPE_V2
    short = ParentWeld('short', (1., 8.), (1.8, 8.))
    catalog = build_legal_pattern_catalog((short,), CONFIG, FORMAL_SCOPE_V2)
    assert [p.kind for p in catalog['short']] == [SplitKind.WHOLE]
    # Use a smaller overlap only to construct a mandatory infeasibility fixture.
    config = ScientificConfig(delta_y=.2)
    crossing = ParentWeld('crossing', (1., 5.7), (1., 6.3))
    with pytest.raises(ValueError, match='mandatory Y family is empty'):
        build_legal_pattern_catalog((crossing,), config, FORMAL_SCOPE_V2)


def test_y_expansion_changes_rail_specific_weighted_centers():
    parents=(ParentWeld('u',(2.,8.),(4.,8.)),ParentWeld('l',(14.,2.),(16.,2.)),
             ParentWeld('shared',(7.,5.6),(13.,6.4)))
    old=ScientificConfig(delta_x=.2,delta_y=.2)
    assert frozen_handover_centers(parents,old)==(3.,15.)
    assert frozen_handover_centers(parents,CONFIG)==(10.,10.)
    assert frozen_handover_centers(tuple(reversed(parents)),CONFIG)==(10.,10.)


@pytest.mark.parametrize('rail,robots,y', ((Rail.UPPER,(0,1),8.),(Rail.LOWER,(2,3),2.)))
def test_outer_x_canonical_catalog_and_fixed_robot_pair(rail,robots,y):
    from mrta_reference.solution import canonicalize
    from mrta_reference.scope import FORMAL_SCOPE_V2
    from mrta_reference.geometry import build_legal_pattern_catalog
    parent=ParentWeld('p',(1.,y),(5.,y))
    catalog=build_legal_pattern_catalog((parent,),CONFIG,FORMAL_SCOPE_V2)
    pattern=next(p for p in catalog['p'] if p.point_id=='BX_OUTER_LOWER')
    solution=canonicalize((parent,),(pattern,),{robots[0]:('p::0',),robots[1]:('p::1',)},CONFIG,scope=FORMAL_SCOPE_V2)
    assert solution.patterns==(pattern,)
    with pytest.raises(ValueError,match='spatial children'):
        canonicalize((parent,),(pattern,),{robots[1]:('p::0',),robots[0]:('p::1',)},CONFIG,scope=FORMAL_SCOPE_V2)
    with pytest.raises(ValueError,match='absent from legal catalog'):
        canonicalize((parent,),(pattern,),{robots[0]:('p::0',),robots[1]:('p::1',)},ScientificConfig(delta_x=.2,delta_y=.2),scope=FORMAL_SCOPE_V2)


@pytest.mark.parametrize('point_id', ('BY_OUTER_LOWER','BY_CENTER','BY_OUTER_UPPER'))
def test_new_y_cut_is_canonical_and_independently_certified(point_id):
    from mrta_reference.solution import canonicalize
    from mrta_reference.scope import FORMAL_SCOPE_V2
    from mrta_reference.scheduler import NativeReferenceEvaluator
    from mrta_reference.certifier import certify_schedule
    from mrta_reference.model import ScheduleStatus
    parent=ParentWeld('p',(2.,4.),(2.,8.))
    pattern=next(p for p in generate_y_split_patterns(parent,CONFIG) if p.point_id==point_id)
    sol=canonicalize((parent,),(pattern,),{2:('p::0',),0:('p::1',)},CONFIG,scope=FORMAL_SCOPE_V2)
    # The upper robot leaves the cut; both robots must not finish on it.
    schedule=NativeReferenceEvaluator(FORMAL_SCOPE_V2)(sol,CONFIG,orientations={0:(0,),2:(0,)})
    assert schedule.status is ScheduleStatus.FEASIBLE
    assert certify_schedule(sol,schedule,CONFIG,scope=FORMAL_SCOPE_V2).certified
    forged=replace(schedule,operations=())
    assert not certify_schedule(sol,forged,CONFIG,scope=FORMAL_SCOPE_V2).certified


@pytest.mark.parametrize('mid_y', (5.8,6.2))
def test_midpoint_on_removed_y_line_keeps_its_new_identity_and_certifies(mid_y):
    from mrta_reference.solution import canonicalize
    from mrta_reference.scope import FORMAL_SCOPE_V2
    from mrta_reference.scheduler import NativeReferenceEvaluator
    from mrta_reference.certifier import certify_schedule
    parent=ParentWeld('p',(1.,mid_y-1.),(5.,mid_y+1.))
    pattern=next(p for p in generate_y_split_patterns(parent,CONFIG) if p.point_id=='MIDPOINT')
    sol=canonicalize((parent,),(pattern,),{2:('p::0',),0:('p::1',)},CONFIG,scope=FORMAL_SCOPE_V2)
    schedule=NativeReferenceEvaluator(FORMAL_SCOPE_V2)(sol,CONFIG,orientations={0:(0,),2:(0,)})
    report=certify_schedule(sol,schedule,CONFIG,scope=FORMAL_SCOPE_V2)
    assert report.certified,report.errors


def test_outer_x_shared_point_has_no_continuous_interference_exception():
    from mrta_reference.solution import canonicalize
    from mrta_reference.scope import FORMAL_SCOPE_V2
    from mrta_reference.scheduler import NativeReferenceEvaluator
    from mrta_reference.certifier import certify_schedule
    from mrta_reference.model import OperationKind,ScheduleStatus
    parent=ParentWeld('p',(1.,8.),(5.,8.))
    pattern=next(p for p in generate_x_split_patterns(parent,3.,CONFIG,rail=Rail.UPPER) if p.point_id=='BX_OUTER_LOWER')
    sol=canonicalize((parent,),(pattern,),{0:('p::0',),1:('p::1',)},CONFIG,scope=FORMAL_SCOPE_V2)
    schedule=NativeReferenceEvaluator(FORMAL_SCOPE_V2)(sol,CONFIG,orientations={0:(0,),1:(1,)})
    assert schedule.status is ScheduleStatus.FEASIBLE
    assert certify_schedule(sol,schedule,CONFIG,scope=FORMAL_SCOPE_V2).certified
    # Forge both children reaching the common cut simultaneously.
    offsets={}
    for robot in (0,1):
        offsets[robot]=min(o.start_time for o in schedule.operations if o.robot_id==robot and o.kind is OperationKind.SETUP)
    left,right=blocks_for_pattern(parent,pattern,CONFIG)
    delay={0:(right.length-left.length)/CONFIG.weld_speed,1:0.}
    operations=tuple(replace(o,start_time=o.start_time-offsets[o.robot_id]+delay[o.robot_id],end_time=o.end_time-offsets[o.robot_id]+delay[o.robot_id])
                     for o in schedule.operations if o.kind is not OperationKind.WAIT)
    forged=replace(schedule,operations=operations)
    report=certify_schedule(sol,forged,CONFIG,scope=FORMAL_SCOPE_V2)
    assert not report.certified
    assert any('interference:' in error or 'order violation' in error for error in report.errors)


@pytest.mark.parametrize('axis', ('Y', 'X'))
def test_removed_inner_cut_cannot_reenter_formal_catalog(axis):
    from mrta_reference.solution import canonicalize
    from mrta_reference.scope import FORMAL_SCOPE_V2
    if axis=='Y':
        parent=ParentWeld('p',(2.,5.),(2.,7.))
        pattern=SplitPattern('p',SplitKind.Y_SPLIT,.4,'BY_LOWER',True)
        routes={2:('p::0',),0:('p::1',)}
    else:
        parent=ParentWeld('p',(1.,8.),(5.,8.))
        pattern=SplitPattern('p',SplitKind.X_SPLIT,.45,'BX_LOWER',rail=Rail.UPPER)
        routes={0:('p::0',),1:('p::1',)}
    with pytest.raises(ValueError,match='absent from legal catalog'):
        canonicalize((parent,),(pattern,),routes,CONFIG,scope=FORMAL_SCOPE_V2)





def test_new_outer_x_does_not_replace_existing_midpoint_identity():
    parent=ParentWeld('p',(1.,8.),(4.,8.))
    old=generate_x_split_patterns(parent,3.,ScientificConfig(delta_x=.2,delta_y=.2),rail=Rail.UPPER)
    new=generate_x_split_patterns(parent,3.,CONFIG,rail=Rail.UPPER)
    assert next(p for p in old if p.t==.5).point_id=='MIDPOINT'
    assert next(p for p in new if p.t==.5).point_id=='MIDPOINT'


def _assignment_fixed_fixture():
    import numpy as np
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import ParentWeld, ScientificConfig
    from mrta_search.gnn_vns_br import FixedWorkspace
    c = ScientificConfig()
    ts = generate_taskset((
        ParentWeld('p', (0., 9.), (6.6, 9.)),
        ParentWeld('a', (2., 10.), (3., 10.)),
        ParentWeld('b', (7., 9.), (8., 9.)),
        ParentWeld('c', (12., 9.), (13., 9.)),
        ParentWeld('d', (16., 9.), (17., 9.)),
        ParentWeld('l', (1., 2.), (2., 2.)),
        ParentWeld('r', (15., 2.), (16., 2.))))
    w = FixedWorkspace(ts, c)
    names = [('p::job_000_003', 'a::seg_000', 'b::seg_000'),
             ('p::job_003_006', 'c::seg_000', 'd::seg_000'),
             ('l::seg_000',), ('r::seg_000',)]
    routes = [np.array([w.index[n] for n in row], np.int64) for row in names]
    bits = [np.array([i % 2 for i in range(len(row))], np.int64) for row in names]
    return w, w.evaluate(routes, bits)














def test_assignment_graph_has_separate_task_robot_features_and_directed_costs():
    import random
    import numpy as np
    import pytest
    from mrta_search.gnn_vns_br import NODE_FEATURES, EDGE_FEATURES, local_graph
    w, state = _assignment_fixed_fixture()
    graph = local_graph(w,state,())
    assert len(NODE_FEATURES)==12 and len(EDGE_FEATURES)==4
    robot_base = len(graph.nodes)-4
    assert robot_base==len(w.taskset.tasks)
    assert np.all(graph.nodes[:robot_base,0].numpy()==1)
    assert np.array_equal(graph.nodes[-4:,2:6].numpy(),np.eye(4))
    assert np.allclose(graph.nodes[-4:,8].numpy(),state.loads/w.normalization.time_ref)
    node_ids=dict(enumerate(graph.atom_nodes))
    owners={j:r for r in range(4) for n in state.routes[r] for j in w.job_atoms[n]}
    seen_robot_edges = {j:set() for j in range(robot_base)}
    attrs = {}
    asymmetric = False
    for (a,b),kind,attr in zip(graph.edges.t().tolist(),graph.relations.tolist(),graph.edge_attr.tolist()):
        attrs[a,b,kind]=attr
        if kind==1 and a<robot_base:
            n=node_ids[a];r=b-robot_base
            seen_robot_edges[a].add(r)
            assert attr[0]==float(w.numeric.eligible[n,r])
            assert attr[1]==float(owners[a]==r)
            tail,bit=int(state.routes[r][-1]),int(state.bits[r][-1])
            assert attr[2:]==pytest.approx(w.numeric.travel[tail,n,bit,:]/w.normalization.time_ref)
        elif kind==6:
            n,m=node_ids[a],node_ids[b]
            expected=w.numeric.travel[n,m].reshape(4)/w.normalization.time_ref
            assert attr==pytest.approx(expected)
        elif kind in (2,3):
            assert attr==[0.,0.,0.,0.]
            assert graph.parent_ids[a]==graph.parent_ids[b]
            assert abs(a-b)==1
    assert all(robots==set(range(4)) for robots in seen_robot_edges.values())
    assert set(graph.relations.tolist())==set(range(7))
    for r in range(4):
        for i in range(1,len(state.routes[r])):
            a,b=map(int,state.routes[r][i-1:i+1]);da,db=map(int,state.bits[r][i-1:i+1])
            aa=w.job_atoms[a][::1 if da==0 else -1]
            bb=w.job_atoms[b][::1 if db==0 else -1]
            forward=attrs[aa[-1],bb[0],4][2]
            reverse=attrs[bb[-1],aa[0],5][2]
            assert forward==pytest.approx(w.numeric.travel[a,b,da,db]/w.normalization.time_ref)
            assert reverse==pytest.approx(w.numeric.travel[b,a,db,da]/w.normalization.time_ref)
            asymmetric |= abs(forward-reverse)>1.e-7
    assert asymmetric


def test_assignment_job_robot_edges_use_inherited_eligibility_inside_shared_band():
    import random
    import numpy as np
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import ParentWeld,ScientificConfig
    from mrta_search.gnn_vns_br import FixedWorkspace,local_graph
    c=ScientificConfig()
    ts=generate_taskset((ParentWeld('upper',(0.,5.5),(12.,7.5)),))
    w=FixedWorkspace(ts,c);n=w.index['upper::seg_000']
    assert max(w.numeric.points[n,:,1])<c.by[1]
    assert w.numeric.eligible[n].tolist()==[True,True,False,False]
    raw=[w.numeric.atomic_nodes[:1],w.numeric.atomic_nodes[1:],np.empty(0,np.int64),np.empty(0,np.int64)]
    ds=[np.zeros(len(r),np.int64) for r in raw]
    from mrta_baselines.hga import _merge_fixed_arrays
    raw,ds=_merge_fixed_arrays(raw,ds,w.numeric.fixed_starts,w.numeric.fixed_stops,w.numeric.fixed_lookup)
    state=w.evaluate(raw,ds)
    graph=local_graph(w,state,());base=len(graph.nodes)-4
    job_node=graph.atom_nodes.index(n)
    for robot in range(4):
        edge=next(k for k,(a,b) in enumerate(graph.edges.t().tolist()) if a==job_node and b==base+robot)
        assert graph.edge_attr[edge,0].item()==float(robot<2)


def test_assignment_edge_attributes_change_attention_and_receive_gradients():
    import torch
    from mrta_search.gnn_vns_br import SparseGATLayer
    layer=SparseGATLayer(1,hidden=4,heads=1)
    with torch.no_grad():
        layer.linear.weight.fill_(1.)
        layer.source.zero_();layer.destination.zero_();layer.relation.weight.zero_()
        layer.edge_bias.weight.zero_();layer.edge_bias.weight[0,2]=2.
    x=torch.tensor([[0.],[1.],[2.]])
    edges=torch.tensor([[0,1],[2,2]])
    relation=torch.tensor([5,5])
    plain=torch.zeros((2,4))
    changed=plain.clone();changed[1,2]=1.;changed.requires_grad_()
    a=layer(x,edges,relation,plain)[2]
    b=layer(x,edges,relation,changed)[2]
    assert torch.all(b>a)
    b.sum().backward()
    assert changed.grad[:,2].abs().sum()>0
    with torch.no_grad():
        layer.edge_bias.weight.zero_();layer.edge_bias.weight[0,0]=2.
    changed=plain.clone();changed[1,0]=1.
    assert torch.all(layer(x,edges,relation,changed)[2]>a)




def test_assignment_complete_graph_retains_unassigned_tasks_without_rescheduling(monkeypatch):
    from dataclasses import replace
    import numpy as np
    import mrta_search.gnn_vns_br as br
    from mrta_reference.model import ScheduleStatus
    w,state=_assignment_fixed_fixture()
    assert w.evaluate(state.routes,state.bits) is state
    calls=w.evaluations
    def forbidden(*a,**k):raise AssertionError('graph construction must not schedule')
    monkeypatch.setattr(br,'_priority_arrays',forbidden)
    partial=replace(state,routes=[np.empty(0,np.int64) for _ in range(4)],
        bits=[np.empty(0,np.int64) for _ in range(4)],value=float('inf'),
        evaluation_status=ScheduleStatus.DEADLOCK,completion=np.zeros(4),loads=np.zeros(4),
        operations=[np.empty((0,9)) for _ in range(4)])
    graph=br.local_graph(w,partial,[])
    assert len(graph.nodes)==len(w.taskset.tasks)+4 and not graph.feedback_valid.any()
    assert not graph.nodes[:-4,9:12].any()
    assert w.evaluations==calls and w.evaluate(state.routes,state.bits) is state
    for r in range(4):
        from mrta_baselines.wag_vns import _home
        expected=2*np.array(_home(r,w.config))/np.array([20.,12.])-1
        assert np.allclose(graph.nodes[-4+r,6:8],expected)
    bad=[route.copy() for route in state.routes];bad[0][0]=-1
    assert w.evaluate(bad,state.bits).status is ScheduleStatus.INFEASIBLE


def test_assignment_robot_features_use_recorded_move_wait_and_actual_processing():
    import numpy as np
    from mrta_baselines.hga import _merge_fixed_arrays
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_search.gnn_vns_br import FeatureConfig,FixedWorkspace,local_graph
    c=ScientificConfig(weld_speed=1.,empty_speed=100.,t_pre=1.,t_post=1.)
    ts=generate_taskset((ParentWeld('a',(1.,9.),(2.,9.)),ParentWeld('b',(17.,9.),(18.,9.)),
                        ParentWeld('c',(14.,9.),(20.,9.))),c)
    w=FixedWorkspace(ts,c,normalization=FeatureConfig(time_ref=10.))
    routes=[np.array([n for n in w.numeric.atomic_nodes if w.numeric.parent_index[n]<2]),
            np.array([n for n in w.numeric.atomic_nodes if w.numeric.parent_index[n]==2]),
            np.empty(0,np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(row),np.int64) for row in routes]
    routes,bits=_merge_fixed_arrays(routes,bits,w.numeric.fixed_starts,w.numeric.fixed_stops,w.numeric.fixed_lookup)
    state=w.evaluate(routes,bits)
    assert state.feasible and sum(op[8]==4 for ops in state.operations for op in ops)>0
    graph=local_graph(w,state,[])
    for r,ops in enumerate(state.operations):
        recorded=[sum(op[6]-op[5] for op in ops if op[8]==kind) for kind in (0,4)]
        expected=[sum(c.process_time(w.lengths[n]) for n in state.routes[r]),recorded[0],state.completion[r],recorded[1]]
        assert np.allclose(graph.nodes[-4+r,8:12],np.array(expected)/10.)
    assert graph.feedback_valid.all()










def test_assignment_feedback_valid_masks_partial_times_and_changes_robot_embeddings():
    from dataclasses import replace
    import numpy as np
    import torch
    from mrta_reference.model import ScheduleStatus
    from mrta_search.gnn_vns_br import AssignmentGAT,local_graph
    torch.set_num_threads(1);torch.manual_seed(31)
    w,state=_assignment_fixed_fixture()
    partial_ops=[np.array([[2.,0.,0.,1.,0.,0.,2.,0.,0.],
                          [3.,1.,0.,1.,0.,2.,5.,0.,4.]]) for _ in range(4)]
    partial=replace(state,operations=partial_ops,completion=np.full(4,5.))
    for status in (ScheduleStatus.DEADLOCK,ScheduleStatus.INFEASIBLE,ScheduleStatus.NUMERIC_FAILURE):
        graph=local_graph(w,replace(partial,evaluation_status=status),())
        assert graph.nodes.shape[1]==12 and graph.edge_attr.shape[1]==4
        assert graph.feedback_valid.shape==(4,) and not graph.feedback_valid.any()
        assert not graph.nodes[-4:,9:12].any()
        assert np.allclose(graph.nodes[-4:,8],state.loads/w.normalization.time_ref)
    feasible=local_graph(w,replace(partial,evaluation_status=ScheduleStatus.FEASIBLE),())
    assert feasible.feedback_valid.all()
    assert np.allclose(feasible.nodes[-4:,9:12],np.array([2.,5.,3.])/w.normalization.time_ref)
    model=AssignmentGAT()
    changed=replace(graph,feedback_valid=torch.ones(4,dtype=torch.bool))
    assert not torch.allclose(model.encode(graph)[-4:],model.encode(changed)[-4:])
    scores=model(graph)
    eligible=torch.from_numpy(w.numeric.eligible[list(w.atom_nodes)])
    scores[eligible].square().mean().backward()
    assert torch.isfinite(scores[eligible]).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.feedback_embedding.weight.grad.abs().sum()>0


























































def test_deadlock_diagnostic_cached_trace_does_not_reschedule(monkeypatch):
    from mrta_search import gnn_vns_br as br
    old,state=_assignment_fixed_fixture()
    w=br.FixedWorkspace(old.taskset,diagnose=True)
    calls=[];kernel=br._priority_arrays
    def observed(*a,**kw):
        assert 'diagnostic' in kw and 'pair_status' not in kw
        calls.append(1)
        return kernel(*a,**kw)
    monkeypatch.setattr(br,'_priority_arrays',observed)
    traced=w.evaluate(state.routes,state.bits)
    assert w.evaluate(state.routes,state.bits) is traced and calls==[1]
    monkeypatch.setattr(br,'_priority_arrays',lambda *a,**kw: (_ for _ in ()).throw(
        AssertionError('diagnosis scheduled an already evaluated final state')))
    detail=w.diagnostic_record(traced)
    assert detail['available'] and detail['evaluation_status']==traced.status.value
    assert w.evaluations==1 and calls==[1]
