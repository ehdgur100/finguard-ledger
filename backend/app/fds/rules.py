"""Configurable rule-based FDS scorer with explainable reason codes."""

from __future__ import annotations

from app.fds.features import FeatureVector
from app.models import Account, FdsConfig


def evaluate_rules(
    features: FeatureVector,
    sender_account: Account,
    receiver_account: Account,
    cfg: FdsConfig,
) -> tuple[int, list[str], bool]:
    """Evaluate dynamic risk rules and return `(rule_score_0_100, reason_codes, hard_block)`."""
    score = 0
    reasons: list[str] = []
    hard_block = False

    if sender_account.is_blacklisted or receiver_account.is_blacklisted:
        score += 95
        reasons.append("BLACKLISTED_ACCOUNT")
        hard_block = True

    if features.amount_minor >= cfg.very_high_amount_threshold:
        score += 50
        reasons.append("VERY_HIGH_SINGLE_AMOUNT")
    elif features.amount_minor >= cfg.high_amount_threshold:
        score += 25
        reasons.append("HIGH_SINGLE_AMOUNT")

    if features.tx_count_1m >= cfg.velocity_1m_limit:
        score += 35
        reasons.append("VELOCITY_BURST_1M")

    if features.amount_sum_10m + features.amount_minor >= cfg.cumulative_10m_limit:
        score += 20
        reasons.append("CUMULATIVE_AMOUNT_10M")

    near_limit_floor = int(cfg.structuring_ratio_min * cfg.high_amount_threshold)
    if (
        near_limit_floor <= features.amount_minor < cfg.high_amount_threshold
        and features.near_limit_count_10m >= 1
    ):
        score += 40
        reasons.append("STRUCTURING_PATTERN")

    if features.is_new_beneficiary == 1 and features.amount_minor >= cfg.new_beneficiary_high_amount:
        score += 15
        reasons.append("NEW_BENEFICIARY_HIGH_AMOUNT")

    if features.is_night_hour == 1 and features.amount_minor >= cfg.night_high_amount:
        score += 15
        reasons.append("NIGHT_HIGH_AMOUNT")

    if features.amount_zscore >= cfg.zscore_threshold:
        score += 15
        reasons.append("ACCOUNT_ZSCORE_SPIKE")

    return min(100, score), reasons, hard_block
