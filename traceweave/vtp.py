"""TraceWeave | VTP. Match ordered calls and score verified progress."""

import json


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def arguments(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def nonempty(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list)):
        return bool(value)
    return True  # zero and False are annotated values, not missing arguments


def normalized(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalized(v) for v in value]
    return value


def args_match(reference, actual):
    """Compare only nonempty annotated keys without coercing value types."""
    reference, actual = arguments(reference), arguments(actual)
    if reference is None or actual is None:
        return False
    for key, value in reference.items():
        if not nonempty(value):
            continue
        if key not in actual:
            return False
        if isinstance(value, dict):
            if not args_match(value, actual[key]):
                return False
        else:
            try:
                if canonical(normalized(value)) != canonical(normalized(actual[key])):
                    return False
            except (TypeError, ValueError):
                return False  # malformed/non-finite candidate values earn no credit
    return True


def call_matches(reference, actual):
    return ((reference.get("tool") or reference.get("name")) == actual.get("tool")
            and args_match(reference.get("args", reference.get("kwargs", {})),
                           actual.get("args", {})))


def alignment(reference, actual, matches=call_matches):
    """LCS with one-to-one witnesses, so repeated calls cannot inflate credit."""
    dp = [[0] * (len(actual) + 1) for _ in range(len(reference) + 1)]
    for i, goal in enumerate(reference, 1):
        for j, call in enumerate(actual, 1):
            dp[i][j] = (dp[i-1][j-1] + 1 if matches(goal, call)
                        else max(dp[i-1][j], dp[i][j-1]))
    i, j, pairs = len(reference), len(actual), []
    while i and j:
        if matches(reference[i-1], actual[j-1]):
            pairs.append((i-1, j-1))
            i, j = i-1, j-1
        elif dp[i-1][j] >= dp[i][j-1]:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def score(coverage: float, success: bool, *, goal_count: int) -> float:
    """Combine externally measured coverage with the final outcome.

    A failed outcome with complete coverage reveals one unmet condition.
    Only the caller knows which goals are verifiable.
    """
    if type(success) is not bool:
        raise TypeError("Expected a boolean outcome")
    if not 0 <= coverage <= 1:
        raise ValueError("Coverage must lie in [0, 1]")
    if type(goal_count) is not int or goal_count < 0:
        raise ValueError("Expected a nonnegative goal count")
    if success:
        return 1.0
    if coverage == 1:
        return goal_count / (goal_count + 1)
    return coverage
