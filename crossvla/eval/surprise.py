"""Does world-model surprise predict failure before it happens? (hypothesis H5)"""

import numpy as np
from sklearn.metrics import roc_auc_score


def surprise_metrics(episodes: list[dict], threshold: float, n_exec: int = 8, early_steps: int = 4) -> dict:
    """episodes: {"success", "steps", "surprise": [control steps - 1]}.

    auroc:             mean surprise over the first `early_steps` control steps, as a score for eventual failure.
                       A fixed window and a mean, so failed episodes (which run longer) don't score higher by
                       having more draws.
    median_lead_steps: on failed episodes, env steps from the first threshold crossing to the episode's end.
    false_alarm_rate:  share of successful episodes that ever cross the threshold.
    """
    scores, failed, leads, alarms = [], [], [], []
    for ep in episodes:
        s = ep["surprise"]
        early = s[:early_steps]
        scores.append(float(early.mean()) if len(early) else 0.0)
        failed.append(not ep["success"])
        crossings = np.flatnonzero(s > threshold)
        if ep["success"]:
            alarms.append(len(crossings) > 0)
        elif len(crossings):
            leads.append(ep["steps"] - (crossings[0] + 1) * n_exec)  # surprise[k] is measured at control step k + 1
    return {
        "threshold": threshold,
        "early_steps": early_steps,
        "episodes": len(episodes),
        "failures": int(sum(failed)),
        "auroc": float(roc_auc_score(failed, scores)) if 0 < sum(failed) < len(failed) else None,
        "median_lead_steps": float(np.median(leads)) if leads else None,
        "false_alarm_rate": float(np.mean(alarms)) if alarms else None,
    }
