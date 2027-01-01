"""Clean-room helper library for ancilla-free QEC dropout compilation and verification."""
from .bench_generators import (
    get_cleanroom_code,
    load_base_partition,
    make_bb144_deg5_clean,
    make_bb144_gross_demo,
)
from .body_completeness import check_body_stabilizer_completeness
from .codes import BenchmarkCode, build_benchmark_code, gf2_nullspace, gf2_rank, gf2_rref
from .detector_completeness_gate import check_detector_completeness
from .fair_verifier import (
    build_memory_circuit_from_physical_ticks,
    check_v1_hardware_validity,
    dem_to_matrices,
    find_certified_bb_distance,
    pl_to_eps_layer,
    split_dem_css_channels,
    split_physical_ticks,
)

__all__ = [
    "BenchmarkCode",
    "build_benchmark_code",
    "gf2_rref",
    "gf2_rank",
    "gf2_nullspace",
    "make_bb144_gross_demo",
    "make_bb144_deg5_clean",
    "get_cleanroom_code",
    "load_base_partition",
    "check_body_stabilizer_completeness",
    "check_detector_completeness",
    "build_memory_circuit_from_physical_ticks",
    "check_v1_hardware_validity",
    "dem_to_matrices",
    "find_certified_bb_distance",
    "pl_to_eps_layer",
    "split_dem_css_channels",
    "split_physical_ticks",
]
