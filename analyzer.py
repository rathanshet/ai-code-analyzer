from __future__ import annotations
import json
import subprocess
import tempfile
import os
import re
import pandas as pd
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from litellm import completion

# Load .env file (GROQ_API_KEY, etc.)
load_dotenv(Path(__file__).parent / ".env")

# ---------------------------------------------------------------------------
# Dataset-based authorship helper
# ---------------------------------------------------------------------------
_DATASET_PATH = Path(__file__).parent / "HumanVsAI_CodeDataset.csv"
_dataset: Optional[pd.DataFrame] = None

def _load_dataset() -> Optional[pd.DataFrame]:
    global _dataset
    if _dataset is not None:
        return _dataset
    if _DATASET_PATH.exists():
        _dataset = pd.read_csv(_DATASET_PATH)
        return _dataset
    return None


def _compute_heuristic_score(code: str, language: str) -> dict:
    """
    Lightweight heuristic authorship score from the dataset patterns.
    Returns a dict with 'ai_probability' (0-1) and 'signals'.
    """
    signals = []
    ai_weight = 0.0
    checks = 0

    # 1. Generic variable names (AI tends to use them)
    generic = len(re.findall(r'\b(result|data|output|value|item|element|obj|temp|tmp|helper)\b', code))
    if generic >= 3:
        ai_weight += 0.15
        signals.append("High frequency of generic variable names")
    checks += 1

    # 2. Structured docstrings (AI generates them frequently)
    has_docstring = '"""' in code or "'''" in code
    if has_docstring:
        ai_weight += 0.10
        signals.append("Docstrings detected (common in AI-generated code)")
    checks += 1

    # 3. Perfect alignment / consistent 4-space indentation
    lines = code.splitlines()
    indent_consistent = sum(1 for l in lines if l.startswith("    ")) / max(len(lines), 1)
    if indent_consistent > 0.6:
        ai_weight += 0.08
        signals.append("Highly consistent indentation (AI pattern)")
    checks += 1

    # 4. Long, structured comments
    comment_lines = [l.strip() for l in lines if l.strip().startswith("#") or l.strip().startswith("//")]
    if len(comment_lines) > 3:
        ai_weight += 0.12
        signals.append("Many structured comments (AI often over-comments)")
    checks += 1

    # 5. Type hints usage
    if ":" in code and "->" in code:
        ai_weight += 0.08
        signals.append("Type annotations present")
    checks += 1

    # 6. Longer code with modular structure
    if len(code) > 800 and "def " in code:
        ai_weight += 0.10
        signals.append("Long, well-structured code block")
    checks += 1

    # 7. Dataset language match check
    df = _load_dataset()
    if df is not None:
        lang_col = language.capitalize()
        lang_rows = df[df["Language"].str.lower() == language.lower()]
        if len(lang_rows) > 0:
            ai_rows = lang_rows[lang_rows["Generated"] == "AI"]
            ai_ratio_in_dataset = len(ai_rows) / len(lang_rows)
            # Factor in dataset base rate
            ai_weight += ai_ratio_in_dataset * 0.15
            signals.append(f"Dataset base rate: {ai_ratio_in_dataset:.0%} AI for {language}")
        checks += 1

    # Normalize
    ai_prob = min(ai_weight, 0.90)
    return {"ai_probability": ai_prob, "signals": signals}


# ---------------------------------------------------------------------------
# Ruff static analysis
# ---------------------------------------------------------------------------
def run_ruff(code: str) -> list:
    """Run Ruff linter on Python code and return list of issues."""
    issues = []
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        tmp_path = f.name
    try:
        result = subprocess.run(
            ["/Users/shetu/Library/Python/3.9/bin/ruff", "check", "--output-format=json", tmp_path],
            capture_output=True, text=True
        )
        if result.stdout:
            raw = json.loads(result.stdout)
            for item in raw:
                issues.append({
                    "line": item.get("location", {}).get("row", 0),
                    "col": item.get("location", {}).get("column", 0),
                    "code": item.get("code", ""),
                    "message": item.get("message", ""),
                    "severity": _ruff_severity(item.get("code", ""))
                })
    except Exception as e:
        issues.append({"line": 0, "col": 0, "code": "ERR", "message": str(e), "severity": "Medium"})
    finally:
        os.unlink(tmp_path)
    return issues


def _ruff_severity(code: str) -> str:
    if code.startswith("E9") or code.startswith("F8") or code.startswith("F4"):
        return "High"
    if code.startswith("W") or code.startswith("B"):
        return "Medium"
    return "Low"


# ---------------------------------------------------------------------------
# Main LLM analysis
# ---------------------------------------------------------------------------
def get_llm_analysis(code: str, language: str, filename: str = None) -> dict:
    heuristic = _compute_heuristic_score(code, language)
    heuristic_ai = int(heuristic["ai_probability"] * 100)
    signals_text = "\n".join(f"- {s}" for s in heuristic["signals"]) or "- No strong signals"

    prompt = f"""You are an elite senior software engineer and code forensics expert.
Analyze the following {language} code.

Pre-analysis heuristic signals (from dataset patterns):
{signals_text}
Heuristic AI probability: ~{heuristic_ai}%

**Tasks:**
1. **Authorship Detection**: Determine probability it was written by Human vs AI (LLM). Factor in the heuristic above.
2. **Bugs & Errors**: Find real bugs, security issues, and runtime errors (be specific with line numbers).
3. **Suggestions**: Give 3-5 specific, actionable improvements (performance, readability, best practices).
4. **Refactored Code**: Return a cleaned, improved version.
5. **Summary**: One-sentence quality verdict.

Return ONLY valid JSON with this exact structure:
{{
  "authorship": {{
    "human_percent": 65,
    "ai_percent": 35,
    "reasoning": "Detailed explanation..."
  }},
  "bugs": [
    {{"line": 12, "severity": "High", "message": "Potential division by zero", "category": "Runtime"}}
  ],
  "suggestions": [
    {{"category": "Performance", "message": "Use list comprehension instead of for loop"}}
  ],
  "improved_code": "# full refactored code here",
  "summary": "One sentence summary of overall code quality."
}}

IMPORTANT: The improved_code value must be a single JSON string. Use \\n for newlines, NOT triple quotes.

Code to analyze:
```{language}
{code}
```"""

    try:
        response = completion(
            model="groq/llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        raw = response.choices[0].message.content or ""

        # Robustly extract JSON — find the outermost { ... }
        result = _extract_json(raw)

        # Blend heuristic into LLM authorship score
        llm_ai = result.get("authorship", {}).get("ai_percent", 50)
        blended_ai = int(0.6 * llm_ai + 0.4 * heuristic_ai)
        blended_human = 100 - blended_ai
        result["authorship"]["ai_percent"] = blended_ai
        result["authorship"]["human_percent"] = blended_human
        result["authorship"]["heuristic_signals"] = heuristic["signals"]

        return result
    except Exception as e:
        return {"error": f"LLM analysis failed: {str(e)}"}


def _extract_json(text: str) -> dict:
    """Extract and parse the first valid JSON object from raw LLM text."""
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find the outermost { } block
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response")

    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text[start:], start):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i+1])
                    except json.JSONDecodeError:
                        break

    raise ValueError("Could not parse JSON from LLM response")

