from __future__ import annotations

import pytest

from dataflowai.core.topology import Link, LinkKind, MemoryTier, TierKind, Topology, Worker

GB = 10**9


@pytest.fixture
def small_topology() -> Topology:
    """Two GPUs on one node, NVLink between them, PCIe to DRAM, CXL behind DRAM."""
    tiers = [
        MemoryTier("gpu0.hbm", TierKind.HBM, "n0", 1 * GB, 3e12, 1e-7),
        MemoryTier("gpu1.hbm", TierKind.HBM, "n0", 1 * GB, 3e12, 1e-7),
        MemoryTier("n0.dram", TierKind.DRAM, "n0", 8 * GB, 2e11, 1e-7),
        MemoryTier("n0.cxl", TierKind.CXL, "n0", 16 * GB, 6e10, 3e-7),
    ]
    links = [
        Link("nvl01", "gpu0.hbm", "gpu1.hbm", LinkKind.NVLINK, 4e11, 2e-6),
        Link("pcie0", "gpu0.hbm", "n0.dram", LinkKind.PCIE, 5e10, 2e-6),
        Link("pcie1", "gpu1.hbm", "n0.dram", LinkKind.PCIE, 5e10, 2e-6),
        Link("cxl0", "n0.dram", "n0.cxl", LinkKind.CXL, 6e10, 1e-6),
    ]
    workers = [
        Worker("gpu0", "n0", "gpu0.hbm", 5e14),
        Worker("gpu1", "n0", "gpu1.hbm", 5e14),
    ]
    return Topology(tiers, links, workers)
