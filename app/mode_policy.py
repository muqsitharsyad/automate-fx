"""Mode-specific policy and TP R-multiples helper.

Pure standard library module with no generator-global or ML dependencies.
Shared between live SignalGenerator and training label construction
to eliminate target drift.
"""
from typing import Any, List


def _get_setting_val(settings: Any, key: str, default: Any = None) -> Any:
    if settings is None:
        return default
    if isinstance(settings, dict):
        val = settings.get(key)
        return val if val is not None else default
    val = getattr(settings, key, None)
    return val if val is not None else default


def resolve_strategy_mode(settings: Any = None) -> str:
    """Resolve strategy mode (AGGRESSIVE, HYBRID, PRO_TRADER) from settings.

    AUTO mode adapts based on account size and thresholds.
    Preserves valid zero thresholds without silent fallback to defaults.
    """
    if settings is None:
        return "PRO_TRADER"

    tp_strategy = _get_setting_val(settings, "TP_STRATEGY", "CONSERVATIVE")
    tp_strategy = str(tp_strategy).upper() if tp_strategy is not None else "CONSERVATIVE"

    if tp_strategy == "AUTO":
        account_size = float(_get_setting_val(settings, "ACCOUNT_SIZE", 1000.0))
        aggressive_threshold = float(_get_setting_val(settings, "AGGRESSIVE_THRESHOLD", 500.0))
        pro_trader_threshold = float(_get_setting_val(settings, "PRO_TRADER_THRESHOLD", 1000.0))

        if account_size < aggressive_threshold:
            return "AGGRESSIVE"
        elif account_size >= pro_trader_threshold:
            return "PRO_TRADER"
        else:
            return "HYBRID"
    elif tp_strategy == "AGGRESSIVE":
        return "AGGRESSIVE"
    elif tp_strategy == "HYBRID":
        return "HYBRID"
    else:
        return "PRO_TRADER"


def get_tp_r_multiples(strategy_mode: str) -> List[float]:
    """Return [TP1, TP2, TP3] R-multiples for the strategy mode.

    AGGRESSIVE: [1.0, 1.5, 2.2] - Small accounts, TP1=1.0R
    HYBRID:     [0.9, 1.4, 2.0] - Medium accounts, balanced approach
    PRO_TRADER: [0.8, 1.3, 2.0] - Large accounts, runner-friendly
    """
    mode = (strategy_mode or "PRO_TRADER").upper()
    if mode == "AGGRESSIVE":
        return [1.0, 1.5, 2.2]
    elif mode == "HYBRID":
        return [0.9, 1.4, 2.0]
    else:  # PRO_TRADER or default
        return [0.8, 1.3, 2.0]


def get_target_tp1_r(strategy_mode: str) -> float:
    """Return TP1 R-multiple for training labels, matching live generator TP1."""
    return get_tp_r_multiples(strategy_mode)[0]
