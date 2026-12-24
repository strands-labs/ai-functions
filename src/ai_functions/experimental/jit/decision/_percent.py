"""Numbers in the reasons that the planner and acceptance give, shown so that a value never reads as its limit."""

import math


def distinct_percents(value: float, limit: float) -> tuple[str, str]:
    """Format a value and its limit as percentages, with the fewest decimals that tell them apart.

    One decimal is enough unless the two are close, as 0.8496 and 0.85 are, which would both read
    85.0% at one decimal. More decimals are then shown, so that a reason never seems to compare a
    value with an equal limit.

    Args:
        value: The value.
        limit: The limit the value is compared with.

    Returns:
        The value and the limit, as percentages.
    """
    decimals = _decimals_apart(value, limit)
    return f"{value:.{decimals}%}", f"{limit:.{decimals}%}"


def distinct_decimals(value: float, limit: float, fewest: int = 3) -> tuple[str, str]:
    """Format a value and its limit with the fewest decimals, from ``fewest``, that tell them apart.

    At the default ``fewest`` of 3, three decimals are enough unless the two are close, as 0.4996 and
    0.5 are, which would both read 0.500 at three decimals. Up to three more decimals are then shown,
    so that a reason never seems to compare a value with an equal limit.

    Args:
        value: The value.
        limit: The limit the value is compared with.
        fewest: The fewest decimals to show.

    Returns:
        The value and the limit, as decimals.
    """
    for decimals in range(fewest, fewest + 4):
        shown = f"{value:.{decimals}f}", f"{limit:.{decimals}f}"
        if shown[0] != shown[1] or value == limit:
            return shown
    return shown


def confidence_level(z: float) -> str:
    """Return the confidence level of an interval ``z`` standard deviations wide on each side, as a percentage.

    A confidence level is the share of a normal distribution within ``z`` standard deviations of its
    mean, which is 68% for 1.0 and 95% for 1.96, and it is shown with more decimals only when fewer
    would round up to 100%.

    Args:
        z: The interval's width on each side of its center, in standard deviations.

    Returns:
        The level, as a percentage such as ``68%``.
    """
    level = math.erf(z / math.sqrt(2))
    for decimals in range(0, 4):
        shown = f"{level:.{decimals}%}"
        if level >= 1 or float(shown.rstrip("%")) < 100:
            return shown
    return shown


def interval_against_target(
    share: float,
    interval: tuple[float, float],
    z: float,
    end: str,
    target: float,
    parenthesized: bool = True,
    target_name: str = "target",
) -> str:
    """Describe a measured share, its confidence interval, and how one end of the interval compares with a target.

    A reason that the planner or acceptance gives ends with this text. For example, at a ``z`` of
    1.0, a share of 86.1% might read ``(86.1%), with a 68% confidence interval of [81.5%, 89.7%],
    whose lower end, 81.5%, is below the 85.0% target``, where the confidence level follows ``z``.
    The numbers take the fewest decimals that tell the compared end apart from the target, so that a
    bound just under the target never reads as equal to it. With ``z`` at 0, the interval is the
    share itself, and the share is compared with the target directly.

    Args:
        share: The measured share.
        interval: The lower and upper ends of its confidence interval.
        z: The interval's width, in standard deviations.
        end: The end compared with the target, ``lower`` or ``upper``.
        target: The target.
        parenthesized: Whether the share is in parentheses, as after a count ("62 of 72 ... were right
            (86.1%)"), or not, as after "is" ("the pipeline's F1 is 96.1%").
        target_name: What the target is called, such as ``gate target`` when a reason compares with two.

    Returns:
        The text, which starts with the share and ends with the comparison.
    """
    compared = interval[0] if end == "lower" else interval[1]
    decimals = _decimals_apart(compared, target)

    def percent(value: float) -> str:
        return f"{value:.{decimals}%}"

    shown = f"({percent(share)})" if parenthesized else percent(share)
    if z == 0:
        verdict = "below" if share < target else "which reaches"
        return f"{shown}, {verdict} the {percent(target)} {target_name}"
    verdict = "is below" if compared < target else "reaches"
    return (
        f"{shown}, with a {confidence_level(z)} confidence interval of "
        f"[{percent(interval[0])}, {percent(interval[1])}], whose {end} end, {percent(compared)}, "
        f"{verdict} the {percent(target)} {target_name}"
    )


def _decimals_apart(value: float, limit: float) -> int:
    """Return the fewest decimals, from one to four, at which a value and its limit read as different percentages."""
    for decimals in range(1, 5):
        if f"{value:.{decimals}%}" != f"{limit:.{decimals}%}" or value == limit:
            return decimals
    return 4
