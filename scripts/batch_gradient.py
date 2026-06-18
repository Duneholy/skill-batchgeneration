#!/usr/bin/env python3
"""Batch Gradient Descent optimizer using LLM-oracle for strategy evaluation."""
import os
import sys
import json
import argparse
import requests
import re
from pathlib import Path

# Config and constants
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent.parent
SECURITY_PATH = WORKSPACE_DIR.parent / ".security.yml"
CONFIG_PATH = WORKSPACE_DIR.parent / "config.json"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

def get_model() -> str:
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            for model in cfg.get("model_list", []):
                if isinstance(model, dict) and model.get("model"):
                    m = model.get("model")
                    if m.startswith("openrouter/"):
                        return m.split("openrouter/")[1]
                    return m
        except Exception:
            pass
    return "google/gemini-3-flash-preview"

MODEL = get_model()


def get_api_key() -> str:
    env = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env:
        return env
    if SECURITY_PATH.exists():
        try:
            import yaml
            sec = yaml.safe_load(SECURITY_PATH.read_text(encoding="utf-8")) or {}
            for block in (sec.get("model_list") or {}).values():
                if isinstance(block, dict):
                    keys = block.get("api_keys") or []
                    if keys and isinstance(keys, list):
                        return str(keys[0]).strip()
        except Exception:
            text = SECURITY_PATH.read_text(encoding="utf-8", errors="replace")
            match = re.search(r"api_keys:\s*\n\s*-\s*(sk-or-[^\s\"']+)", text)
            if match:
                return match.group(1).strip()
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            for model in cfg.get("model_list", []):
                if isinstance(model, dict):
                    keys = model.get("api_keys") or []
                    if keys and isinstance(keys, list):
                        return str(keys[0]).strip()
            legacy = cfg.get("providers", {}).get("openrouter", {}).get("api_key", "")
            if legacy:
                return str(legacy).strip()
        except Exception:
            pass
    return ""


API_KEY = get_api_key()


def call_llm(prompt: str, system_prompt: str = "") -> str:
    if not API_KEY:
        raise ValueError("OPENROUTER_API_KEY is not set.")
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    # R2: temperature=0.0 for deterministic oracle evaluations
    data = {"model": MODEL, "messages": messages, "temperature": 0.0}
    response = requests.post(API_URL, headers=headers, json=data, timeout=120)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def extract_json(text: str) -> dict:
    match = re.search(r"```json\n(.*?)\n```", text, re.DOTALL)
    if match:
        return json.loads(match.group(1))
    # Try to find first { ... } block
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return json.loads(brace_match.group(0))
    return json.loads(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        base_strategy = config.get("base_strategy", "")
        goal = config.get("goal", "")
        learning_rate = float(config.get("learning_rate", 0.1))
        max_iterations = int(config.get("max_iterations", 5))
    except Exception as e:
        print(json.dumps({"error": f"Config load failed: {e}"}))
        sys.exit(1)

    try:
        # ── Phase 1: Parameterize ──────────────────────────────────
        sys_prompt_p1 = (
            "You are an analytical strategist converting a text strategy "
            "into numerical parameters."
        )
        prompt_p1 = f"""
Goal: {goal}
Strategy: {base_strategy}

Identify 3-5 numerical parameters from the strategy that can be optimized
to achieve the goal.
Define the Loss Function concept (0 to 100 scale, where 0 is perfect
success and 100 is complete failure/violation of constraints).
Output STRICTLY JSON format:
{{
  "parameters": [
    {{"name": "budget", "current_value": 1000, "min": 0, "max": 5000,
      "unit": "$", "description": "Marketing budget"}},
    {{"name": "time_allocation", "current_value": 50, "min": 0, "max": 100,
      "unit": "%", "description": "Time spent on dev"}}
  ],
  "loss_definition": "Weighted sum of ..."
}}
"""
        res_p1 = call_llm(prompt_p1, sys_prompt_p1)
        data_p1 = extract_json(res_p1)
        params = data_p1["parameters"]
        loss_def = data_p1["loss_definition"]

        loss_trajectory = []
        gradient_report = {}
        delta_pct = 0.05
        no_improvement_count = 0
        prev_loss = None

        # ── Phase 2: Iterative Gradient Descent ────────────────────
        for i in range(max_iterations):
            # Generate variants: base + plus/minus for each param
            variants = {"base": {p["name"]: p["current_value"] for p in params}}
            for p in params:
                rng = p["max"] - p["min"]
                if rng <= 0:
                    rng = p["current_value"] or 1
                delta = rng * delta_pct

                v_plus = variants["base"].copy()
                v_plus[p["name"]] = min(p["max"], p["current_value"] + delta)
                variants[f'{p["name"]}_plus'] = v_plus

                v_minus = variants["base"].copy()
                v_minus[p["name"]] = max(p["min"], p["current_value"] - delta)
                variants[f'{p["name"]}_minus'] = v_minus

            # Evaluate batch via LLM oracle
            sys_prompt_p2 = (
                "You are a simulation oracle evaluating strategy variants "
                "against a goal. Be consistent: identical parameters must "
                "receive identical scores."
            )
            prompt_p2 = f"""
Goal: {goal}
Loss Definition (0=perfect, 100=failure): {loss_def}

Evaluate the Loss score (0-100) for each of the following parameter variants.
Think step-by-step about how each change affects the goal and constraints.
Variants:
{json.dumps(variants, indent=2)}

Output STRICTLY JSON mapping variant ID to numerical loss score (integer 0-100):
{{
  "base": 45,
  "budget_plus": 40,
  "budget_minus": 55
}}
"""
            res_p2 = call_llm(prompt_p2, sys_prompt_p2)
            scores = extract_json(res_p2)

            base_loss = scores.get("base", 50)
            loss_trajectory.append(base_loss)

            # ── R1: Proper normalized gradient descent ─────────────
            for p in params:
                name = p["name"]
                l_plus = scores.get(f"{name}_plus", base_loss)
                l_minus = scores.get(f"{name}_minus", base_loss)
                rng = p["max"] - p["min"]
                if rng <= 0:
                    rng = p["current_value"] or 1

                # Gradient: how much loss changes per unit of parameter
                delta = rng * delta_pct
                if delta == 0:
                    continue

                grad = (l_plus - l_minus) / (2.0 * delta)

                # Step proportional to gradient magnitude, scaled by range
                # This ensures parameters with stronger gradients move more
                step = -learning_rate * grad * delta
                # Clamp to ±20% of range per iteration to prevent overshooting
                max_step = rng * 0.2
                step = max(-max_step, min(max_step, step))

                p["current_value"] = max(
                    p["min"], min(p["max"], p["current_value"] + step)
                )

                # Record gradient for reporting (keep strongest across iters)
                grad_abs = abs(l_plus - l_minus)
                if (
                    name not in gradient_report
                    or grad_abs > gradient_report[name]["magnitude"]
                ):
                    if l_plus < l_minus:
                        direction = "Увеличить"
                    elif l_plus > l_minus:
                        direction = "Уменьшить"
                    else:
                        direction = "Не влияет"
                    gradient_report[name] = {
                        "magnitude": grad_abs,
                        "direction": direction,
                        "desc": p["description"],
                    }

            # ── R3: Early stopping ─────────────────────────────────
            if prev_loss is not None:
                if base_loss >= prev_loss:
                    no_improvement_count += 1
                else:
                    no_improvement_count = 0

                if no_improvement_count >= 2:
                    learning_rate *= 0.5
                    if learning_rate < 0.01:
                        # Converged or stuck — stop early
                        break
            prev_loss = base_loss

        # ── Phase 3: Final Strategy Output ─────────────────────────
        sys_prompt_p3 = "You are an expert strategic advisor. Format output as JSON."
        prompt_p3 = f"""
Original Strategy: {base_strategy}
Goal: {goal}
Optimized Parameters:
{json.dumps(params, indent=2)}

We also calculated the sensitivity (gradients) of the outcome to these
parameters:
{json.dumps(gradient_report, indent=2)}

Based on this optimization:
1. Write a detailed, comprehensive "optimized_strategy" in plain Russian
   text. Explain the logic: why these parameters were shifted and how it
   helps achieve the goal. Provide rich context, not just a dry summary.
2. Based on the gradients (sensitivity), extract the top 3-4 most critical
   actionable tasks ("action_plan") that have the highest leverage. Write
   them in plain Russian as actionable directives (e.g. "Увеличить охват
   через партнерства на 30%"). Do not use math jargon.

Output STRICTLY JSON:
{{
  "optimized_strategy": "Подробный текст стратегии...",
  "action_plan": ["Задача 1...", "Задача 2...", "Задача 3..."]
}}
"""
        res_p3 = call_llm(prompt_p3, sys_prompt_p3)
        final_data = extract_json(res_p3)

        # Format loss trajectory for human reading
        loss_summary = " → ".join(str(l) for l in loss_trajectory)

        output = {
            "optimized_strategy": final_data.get("optimized_strategy", ""),
            "action_plan": final_data.get("action_plan", []),
            "iterations_run": len(loss_trajectory),
            "loss_start": loss_trajectory[0] if loss_trajectory else None,
            "loss_end": loss_trajectory[-1] if loss_trajectory else None,
            "loss_trajectory": loss_summary,
            "converged": no_improvement_count >= 2,
        }
        print(json.dumps(output, ensure_ascii=False))

    except Exception as e:
        import traceback

        err = f"{str(e)}\n{traceback.format_exc()}"
        print(json.dumps({"error": err}, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
