"""Hardware presets. Numbers are first-order public figures, to be replaced by
calibration measurements from Phase 1 (see docs/architecture.md, "Calibration").

``hbm_gib`` is the HBM budget left for KV cache after weights and activations; weights
are not modelled as resident objects in v0.
"""

from __future__ import annotations

from collections.abc import Callable

from dataflowai.core.topology import Link, LinkKind, MemoryTier, TierKind, Topology, Worker

GiB = 2**30

# H100-class GPU, bf16 dense at ~50% MFU.
GPU_EFFECTIVE_FLOPS = 5e14
HBM_BW = 3.35e12
NVLINK_BW = 4.0e11  # per direction, per pair through NVSwitch
PCIE_BW = 5.0e10  # Gen5 x16, effective
CXL_BW = 6.0e10
RDMA_BW = 5.0e10  # 400 Gb/s


def single_node(
    gpus: int = 4,
    hbm_gib: float = 60,
    dram_gib: float = 512,
    cxl_gib: float = 256,
    node: str = "n0",
) -> Topology:
    tiers, links, workers = _node(node, gpus, hbm_gib, dram_gib, cxl_gib)
    return Topology(tiers, links, workers)


def multi_node(
    nodes: int = 2,
    gpus_per_node: int = 4,
    hbm_gib: float = 60,
    dram_gib: float = 512,
    cxl_gib: float = 256,
) -> Topology:
    """Nodes joined by RDMA between host DRAMs (no GPUDirect path in v0)."""
    tiers: list[MemoryTier] = []
    links: list[Link] = []
    workers: list[Worker] = []
    for n in range(nodes):
        t, lk, w = _node(f"n{n}", gpus_per_node, hbm_gib, dram_gib, cxl_gib)
        tiers += t
        links += lk
        workers += w
    for i in range(nodes):
        for j in range(i + 1, nodes):
            links.append(
                Link(f"rdma.n{i}-n{j}", f"n{i}.dram", f"n{j}.dram", LinkKind.RDMA, RDMA_BW, 5e-6)
            )
    return Topology(tiers, links, workers)


def _node(
    node: str, gpus: int, hbm_gib: float, dram_gib: float, cxl_gib: float
) -> tuple[list[MemoryTier], list[Link], list[Worker]]:
    dram = f"{node}.dram"
    tiers = [MemoryTier(dram, TierKind.DRAM, node, int(dram_gib * GiB), 2e11, 1e-7)]
    links: list[Link] = []
    workers: list[Worker] = []
    if cxl_gib > 0:
        cxl = f"{node}.cxl"
        tiers.append(MemoryTier(cxl, TierKind.CXL, node, int(cxl_gib * GiB), CXL_BW, 3e-7))
        links.append(Link(f"{node}.cxl", dram, cxl, LinkKind.CXL, CXL_BW, 1e-6))
    for g in range(gpus):
        gid = f"{node}.gpu{g}"
        hbm = f"{gid}.hbm"
        tiers.append(MemoryTier(hbm, TierKind.HBM, node, int(hbm_gib * GiB), HBM_BW, 1e-7))
        links.append(Link(f"{gid}.pcie", hbm, dram, LinkKind.PCIE, PCIE_BW, 2e-6))
        workers.append(Worker(gid, node, hbm, GPU_EFFECTIVE_FLOPS))
    for a in range(gpus):
        for b in range(a + 1, gpus):
            links.append(
                Link(
                    f"{node}.nvl{a}{b}",
                    f"{node}.gpu{a}.hbm",
                    f"{node}.gpu{b}.hbm",
                    LinkKind.NVLINK,
                    NVLINK_BW,
                    2e-6,
                )
            )
    return tiers, links, workers


TOPOLOGIES: dict[str, Callable[..., Topology]] = {
    "single_node": single_node,
    "multi_node": multi_node,
}
