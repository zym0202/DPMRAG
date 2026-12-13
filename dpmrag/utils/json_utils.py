from typing import Optional, Union
import ast
import json
import re

from json_repair import repair_json


def fix_json_format(json_str):
    """Repair common JSON formatting errors."""
    if not json_str or not isinstance(json_str, str):
        return json_str

    original = json_str.strip()

    try:
        json.loads(original)
        return original
    except Exception:
        pass

    fixed = re.sub(r"```(?:json|python)?\s*", "", original)
    fixed = re.sub(r"```\s*$", "", fixed)
    fixed = re.sub(r",\s*<think>.*?</think>", "", fixed, flags=re.DOTALL)
    fixed = re.sub(r"<think>.*?</think>", "", fixed, flags=re.DOTALL)

    fixed = re.sub(r"(\w+)\s*:\s*'([^']*)'", r'\1: "\2"', fixed)
    fixed = re.sub(r"'(\w+)'\s*:", r'"\1":', fixed)

    fixed = re.sub(r"\]\s*\{", "],[{", fixed)
    fixed = re.sub(r"\}\s*\[", "},[{", fixed)

    fixed = re.sub(r"\}\s*\{", "},{", fixed)

    fixed = re.sub(r'"\s*"', '","', fixed)
    fixed = re.sub(r'\]\s*"', '],"', fixed)
    fixed = re.sub(r'"\s*\[', '",[', fixed)

    fixed = re.sub(r"([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)(\s*:\s*)", r'\1"\2"\3', fixed)

    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)

    fixed = re.sub(r":\s*None\s*([,}])", r": null\1", fixed)
    fixed = re.sub(r":\s*True\s*([,}])", r": true\1", fixed)
    fixed = re.sub(r":\s*False\s*([,}])", r": false\1", fixed)

    return fixed.strip()


def extract_json_from_noisy_text(text: str) -> Optional[str]:
    """Extract JSON from a string containing surrounding noise."""
    if not text:
        return None

    json_start_chars = ["[", "{"]
    json_end_chars = ["]", "}"]

    start_pos = -1
    end_pos = -1
    bracket_stack = []

    for i, char in enumerate(text):
        if char in json_start_chars:
            if start_pos == -1:
                start_pos = i
            bracket_stack.append(char)
        elif char in json_end_chars:
            if bracket_stack:
                opening_char = bracket_stack.pop()
                expected_closing = "]" if opening_char == "[" else "}"
                if char == expected_closing:
                    if not bracket_stack and start_pos != -1:
                        end_pos = i
                        break

    if start_pos != -1 and end_pos != -1:
        return text[start_pos : end_pos + 1]

    if start_pos != -1:

        potential_json = text[start_pos:]

        return potential_json

    return None


def repair_with_json_repair(json_str: str) -> Optional[str]:
    """Repair malformed JSON using json-repair."""
    try:
        repaired = repair_json(json_str)
        return repaired
    except Exception as e:
        print(f"JSON repair failed: {e}")
        return None


def safe_extract_json(
    input_data: Union[str, dict, list, None]
) -> Optional[Union[dict, list]]:
    """Safely parse JSON from a string, dictionary, list, or None. Handle leading noise and malformed JSON. Return parsed data or None on failure."""
    if input_data is None:
        return None

    if isinstance(input_data, (dict, list)):
        return input_data

    if isinstance(input_data, str):
        input_str = input_data.strip()
        if not input_str:
            return None

        try:
            return json.loads(input_str)
        except json.JSONDecodeError:
            pass

        clean_json = extract_json_from_noisy_text(input_str)
        if clean_json:
            try:
                return json.loads(clean_json)
            except json.JSONDecodeError:

                pass

        try:
            fixed_json = fix_json_format(input_str)
            return json.loads(fixed_json)
        except json.JSONDecodeError:
            pass

        if clean_json:
            try:
                fixed_clean_json = fix_json_format(clean_json)
                return json.loads(fixed_clean_json)
            except json.JSONDecodeError:
                pass

        try:
            repaired_json = repair_with_json_repair(input_str)
            if repaired_json:
                return json.loads(repaired_json)
        except Exception:
            pass

        if clean_json:
            try:
                repaired_clean_json = repair_with_json_repair(clean_json)
                if repaired_clean_json:
                    return json.loads(repaired_clean_json)
            except Exception:
                pass

        if clean_json:
            try:
                step1 = fix_json_format(clean_json)
                step2 = repair_with_json_repair(step1)
                if step2:
                    return json.loads(step2)
            except Exception:
                pass

        try:

            array_pattern = r"\[\s*\{[\s\S]*?\}\s*\]"
            array_matches = re.findall(array_pattern, input_str)
            for match in array_matches:
                try:

                    fixed_match = fix_json_format(match)
                    repaired_match = repair_with_json_repair(fixed_match)
                    if repaired_match:
                        return json.loads(repaired_match)
                except Exception:
                    continue
        except Exception:
            pass

        try:

            if (input_str.startswith("[") and input_str.endswith("]")) or (
                input_str.startswith("{") and input_str.endswith("}")
            ):
                parsed = ast.literal_eval(input_str)
                if isinstance(parsed, (dict, list)):
                    return parsed
        except (ImportError, SyntaxError, ValueError):
            pass

    return None
