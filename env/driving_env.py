import random
from typing import Literal
from pydantic import BaseModel
from env.tasks import get_task, list_tasks


class DrivingObservation(BaseModel):
    speed:        float
    target_speed: float
    distance:     float
    ttc:          float


class DrivingAction(BaseModel):
    action: Literal["accelerate", "brake", "maintain"]


class DrivingReward(BaseModel):
    value:   float
    done:    bool
    success: bool


class DrivingEnv:
    """
    AutoDrive RL Environment

    Actions:
        accelerate  -> speed +2
        brake       -> speed -2
        maintain    -> speed unchanged

    State:
        speed, target_speed, distance, ttc

    Critical events -> immediate -200 reward, episode ends:
        high_speed_collision, extreme_overspeed, pedestrian_violation
    """

    VALID_ACTIONS    = ["accelerate", "brake", "maintain"]
    ACTION_MAP       = {"accelerate": 2.0, "brake": -2.0, "maintain": 0.0}

    MAX_SPEED        = 30
    MAX_ERROR        = 20
    SMOOTH_THRESHOLD = 10
    OVERSPEED_WEIGHT = 2
    EVENT_WEIGHT     = 5
    TTC_THRESHOLD    = 2.0
    HIGH_SPEED_THRESH = 25

    def __init__(self, task_name: str = "easy"):
        self.task      = get_task(task_name)
        self.task_name = task_name
        self.reset()

    def reset(self) -> dict:
        self.speed          = 0.0
        self.prev_speed     = 0.0
        self.target_speed   = float(self.task.get("target_speed", random.uniform(10, 25)))
        self.distance       = 100.0
        self.total_distance = 100.0
        self.ttc            = 10.0
        self.done           = False

        self.total_step_reward  = 0.0
        self.total_event_reward = 0.0
        self.near_miss_count    = 0
        self.collision          = False
        self.total_speed_error  = 0.0
        self.steps              = 0
        self.successful_events  = 0
        self.total_events       = 0

        return self.state()

    def state(self) -> dict:
        return {
            "speed":        round(self.speed, 2),
            "target_speed": round(self.target_speed, 2),
            "distance":     round(self.distance, 2),
            "ttc":          round(self.ttc, 2),
        }

    def step(self, action):
        if self.done:
            return self.state(), 0.0, True, {"message": "Episode already finished."}

        # Accept both string action and dict with acceleration key
        if isinstance(action, str):
            if action not in self.VALID_ACTIONS:
                return self.state(), -0.5, False, {"message": f"Invalid action: {action}"}
            acc = self.ACTION_MAP[action]
        else:
            acc = action.get("acceleration", 0.0)

        info = {}

        self.prev_speed = self.speed
        self.speed      = max(0.0, self.speed + acc)
        self.distance   = max(0.0, self.distance - self.speed * 0.1)
        self.ttc        = self.distance / max(self.speed, 0.1)

        # Critical collision at high speed
        if self.distance <= 0 and self.speed > self.HIGH_SPEED_THRESH:
            self.collision = True
            self.done      = True
            info["safety"] = 0.0
            info["message"] = "high_speed_collision"
            return self.state(), -200.0, True, info

        # Extreme overspeed
        if self.speed > self.MAX_SPEED * 1.5:
            self.done = True
            info["safety"] = 0.0
            info["message"] = "extreme_overspeed"
            return self.state(), -200.0, True, info

        # Step reward
        speed_error = abs(self.speed - self.target_speed)
        self.total_speed_error += speed_error
        speed_score = max(0.0, 1.0 - speed_error / self.MAX_ERROR)

        overspeed_penalty = 0.0
        if self.speed > self.MAX_SPEED:
            overspeed_penalty = (self.speed - self.MAX_SPEED) * self.OVERSPEED_WEIGHT

        speed_change     = abs(self.speed - self.prev_speed)
        smoothness_score = max(0.0, 1.0 - speed_change / self.SMOOTH_THRESHOLD)

        step_reward = (
            0.6 * speed_score
            + 0.3 * smoothness_score
            - 0.5 * overspeed_penalty
        )
        self.total_step_reward += step_reward

        # Obstacle events (medium + hard only)
        if self.task.get("obstacles", False) and random.random() < 0.05:
            self.total_events += 1
            if self.ttc > 2:
                self.successful_events += 1
                self.total_event_reward += self.EVENT_WEIGHT * 10
            else:
                self.total_event_reward += self.EVENT_WEIGHT * -20
                self.near_miss_count += 1
                info["near_miss"] = True

        # Pedestrian events (hard only)
        if self.task.get("pedestrians", False) and random.random() < 0.05:
            self.total_events += 1
            if self.speed < 5:
                self.successful_events += 1
            else:
                self.collision = True
                self.done      = True
                info["safety"] = 0.0
                info["message"] = "pedestrian_violation"
                return self.state(), -200.0, True, info

        safety_score = max(0.0, 1.0 - self.near_miss_count * 0.1)
        final_reward = self.total_step_reward + self.total_event_reward + 100.0 * safety_score

        self.steps += 1
        info["safety"] = round(safety_score, 3)

        if self.steps >= self.task.get("max_steps", 100):
            self.done = True
            info["message"] = "Step limit reached."

        return self.state(), round(final_reward, 2), self.done, info

    def get_metrics(self) -> dict:
        return {
            "total_speed_error": self.total_speed_error,
            "steps":             self.steps,
            "collision":         self.collision,
            "near_miss_count":   self.near_miss_count,
            "successful_events": self.successful_events,
            "total_events":      self.total_events,
            "distance":          self.distance,
            "total_distance":    self.total_distance,
        }

    @staticmethod
    def available_tasks() -> list:
        return list_tasks()
