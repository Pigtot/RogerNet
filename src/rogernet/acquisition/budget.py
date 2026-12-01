# ------------------------------------------------------------
# budget.py — the transfer budget (default 5 GB, configs/default.yaml).
#
# Before any download we know its expected byte size (the "plan").
# If already-downloaded bytes + the plan exceed the budget, we refuse
# and the caller must choose a smaller subset (or raise the budget).
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass

from rogernet.acquisition import inventory
from rogernet.config import settings

GB = 1_000_000_000


@dataclass
class BudgetCheck:
    used: int          # bytes already in the inventory (transferred)
    planned: int       # bytes this plan would ADD (files not yet present)
    limit: int         # budget in bytes

    @property
    def ok(self) -> bool:
        return self.used + self.planned <= self.limit

    def describe(self) -> str:
        return (
            f"budget {self.limit / GB:.2f} GB | already used {self.used / GB:.3f} GB | "
            f"this plan adds {self.planned / GB:.3f} GB -> "
            f"{'OK' if self.ok else 'OVER BUDGET'}"
        )


def check(planned_new_bytes: int, budget_gb: float | None = None) -> BudgetCheck:
    limit = int((budget_gb or settings()["acquisition"]["budget_gb"]) * GB)
    used = inventory.total_bytes(inventory.load())
    return BudgetCheck(used=used, planned=planned_new_bytes, limit=limit)
