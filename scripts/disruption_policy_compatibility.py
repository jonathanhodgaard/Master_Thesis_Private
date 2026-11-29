"""Compare fixed-network policies across the capacity-preparation migration."""
from copy import deepcopy


def dispatch_policy(policy):
    """Ignore only the upstream power-plant CSV selector, not dispatch settings."""
    result = deepcopy(policy)
    if isinstance(result, dict):
        electricity = result.get("model_context", {}).get("electricity")
        if isinstance(electricity, dict):
            electricity.pop("prepared_powerplants", None)
    return result


def scenario_preparation_metadata(preparation, requested_policy):
    """Adapt only a scenario copy; retain the original preparation provenance."""
    result = deepcopy(preparation)
    original = result.get("policy")
    if dispatch_policy(original) != dispatch_policy(requested_policy):
        raise ValueError("Prepared network policy differs from requested dispatch settings.")
    if original != requested_policy:
        result["source_preparation_policy"] = original
        result["policy"] = deepcopy(requested_policy)
    return result
