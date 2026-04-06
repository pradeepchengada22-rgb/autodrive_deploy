from env.driving_env import DrivingEnv


def compute_scores(metrics: dict) -> dict:
    """Score from live env metrics — used by GET /score."""
    avg_error   = metrics["total_speed_error"] / max(metrics["steps"], 1)
    speed_score = max(0.0, 1.0 - avg_error / 20.0)

    if metrics["collision"]:
        safety_score = 0.0
    else:
        progress     = (metrics["total_distance"] - metrics["distance"]) / metrics["total_distance"]
        penalty      = metrics["near_miss_count"] * 0.1
        safety_score = max(0.0, progress - penalty)

    if metrics["total_events"] == 0:
        event_score = 1.0
    else:
        event_score = metrics["successful_events"] / metrics["total_events"]

    final_score = round(0.3 * speed_score + 0.4 * safety_score + 0.3 * event_score, 4)

    return {
        "speed_score":  round(speed_score, 4),
        "safety_score": round(safety_score, 4),
        "event_score":  round(event_score, 4),
        "final_score":  final_score,
    }


def grade(task_name: str, actions: list) -> dict:
    """
    OpenEnv grader — replays action log through a fresh env.
    Called by inference.py after each episode.
    """
    ACTION_MAP = {
        "accelerate": {"acceleration":  2.0},
        "brake":      {"acceleration": -2.0},
        "maintain":   {"acceleration":  0.0},
    }

    env = DrivingEnv(task_name=task_name)
    env.reset()

    for action in actions:
        mapped = ACTION_MAP.get(action, {"acceleration": 0.0})
        _, _, done, _ = env.step(mapped)
        if done:
            break

    metrics = env.get_metrics()
    scores  = compute_scores(metrics)
    scores["score"] = scores["final_score"]
    return scores
