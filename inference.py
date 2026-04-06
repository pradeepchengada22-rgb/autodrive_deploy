# inference.py
# Agent that interacts with the AutoDrive Environment
# Uses OpenAI client to call an LLM for action decisions
# Emits [START], [STEP], [END] logs as required by OpenEnv spec

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from openai import OpenAI
from env.driving_env import DrivingEnv
from env.grader import grade

# ------------------------------------------------------------------
# Configuration — read from environment variables
# ------------------------------------------------------------------
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

BENCHMARK               = "autodrive-openenv"
MAX_STEPS               = 100
TEMPERATURE             = 0.2
MAX_TOKENS              = 10
SUCCESS_SCORE_THRESHOLD = 0.6

# ------------------------------------------------------------------
# Logging — mandatory OpenEnv format
# ------------------------------------------------------------------
def log_start(task: str, env: str, model: str):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error):
    error_val = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: list):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}", flush=True)

# ------------------------------------------------------------------
# System prompt
# ------------------------------------------------------------------
SYSTEM_PROMPT = """
You are controlling an autonomous vehicle.
Navigate to maintain the target speed safely.

Available actions (reply with ONLY one exact word):
  accelerate  -> increase speed by 2
  brake       -> decrease speed by 2
  maintain    -> keep current speed

Strategy:
  1. If ttc < 2 (collision imminent), always brake
  2. If speed < target_speed, accelerate
  3. If speed > target_speed, brake
  4. Otherwise, maintain

Reply with ONLY the action word. Nothing else.
""".strip()

# ------------------------------------------------------------------
# Build prompt from state
# ------------------------------------------------------------------
def build_prompt(state: dict) -> str:
    return (
        f"speed={state['speed']:.1f}  "
        f"target_speed={state['target_speed']:.1f}  "
        f"distance={state['distance']:.1f}  "
        f"ttc={state['ttc']:.1f}\n"
        f"What is your next action?"
    )

# ------------------------------------------------------------------
# Rule-based fallback
# ------------------------------------------------------------------
def rule_based_action(state: dict) -> str:
    if state["ttc"] < 2.0:
        return "brake"
    if state["speed"] < state["target_speed"] - 0.5:
        return "accelerate"
    if state["speed"] > state["target_speed"] + 0.5:
        return "brake"
    return "maintain"

# ------------------------------------------------------------------
# Get action from LLM with rule-based fallback
# ------------------------------------------------------------------
def get_action(client: OpenAI, state: dict) -> str:
    VALID_ACTIONS = ["accelerate", "brake", "maintain"]
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": build_prompt(state)},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        action = (completion.choices[0].message.content or "").strip().lower()
        action = action.split()[0] if action else ""
        if action not in VALID_ACTIONS:
            print(f"[DEBUG] LLM returned '{action}' — using rule-based fallback", flush=True)
            return rule_based_action(state)
        return action
    except Exception as e:
        print(f"[DEBUG] LLM failed: {e} — using rule-based fallback", flush=True)
        return rule_based_action(state)

# ------------------------------------------------------------------
# Run one episode
# ------------------------------------------------------------------
def run_episode(client: OpenAI, task_name: str) -> float:
    env   = DrivingEnv(task_name=task_name)
    state = env.reset()

    rewards     = []
    steps_taken = 0
    score       = 0.0
    success     = False
    actions_log = []

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        for step in range(1, MAX_STEPS + 1):
            action = get_action(client, state)
            actions_log.append(action)

            state, reward, done, info = env.step(action)

            error = info.get("message") if info.get("safety", 1.0) == 0.0 else None
            rewards.append(reward)
            steps_taken = step

            log_step(step=step, action=action, reward=reward, done=done, error=error)

            if done:
                break

        result  = grade(task_name, actions_log)
        score   = result["score"]
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score

# ------------------------------------------------------------------
# Main — run all 3 tasks
# ------------------------------------------------------------------
def main():
    client     = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    tasks      = ["easy", "medium", "hard"]
    all_scores = {}

    print("=" * 50, flush=True)
    print("AutoDrive — Inference", flush=True)
    print(f"Model : {MODEL_NAME}", flush=True)
    print(f"API   : {API_BASE_URL}", flush=True)
    print("=" * 50, flush=True)

    for task_name in tasks:
        print(f"\n{'='*50}", flush=True)
        print(f"Running task: {task_name.upper()}", flush=True)
        print(f"{'='*50}", flush=True)
        score              = run_episode(client, task_name)
        all_scores[task_name] = score

    print("\n" + "=" * 50, flush=True)
    print("FINAL SCORES", flush=True)
    print("=" * 50, flush=True)
    for task_name, score in all_scores.items():
        status = "PASS" if score >= SUCCESS_SCORE_THRESHOLD else "FAIL"
        print(f"  {task_name:8s} : {score:.2f}  {status}", flush=True)
    avg = sum(all_scores.values()) / len(all_scores)
    print(f"\n  Average  : {avg:.2f}", flush=True)
    print("=" * 50, flush=True)


if __name__ == "__main__":
    main()
