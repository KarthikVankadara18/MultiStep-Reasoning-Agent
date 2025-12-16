import json
from typing import Dict, Any, List


class Prompts:
    @staticmethod
    def _format_examples(examples: List[Dict[str, Any]]) -> str:
        return "\n\n".join(
            f"Question:\n{ex['question']}\n\n{json.dumps(ex['response'], indent=2, ensure_ascii=False)}"
            for ex in examples
        )

    @classmethod
    def get_planner_prompt(cls, question: str) -> str:
        examples = [
            {
                "question": "Alice has 3 red apples and twice as many green apples as red. How many apples does she have?",
                "response": {
                    "reasoning": "Need to find total apples by adding red and green apples",
                    "steps": [
                        "Extract number of red apples (3)",
                        "Calculate green apples: 2 * red_apples",
                        "Add red and green apples for total"
                    ]
                }
            },
            {
                "question": "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?",
                "response": {
                    "reasoning": "Calculate time difference between departure and arrival",
                    "steps": [
                        "Convert times to minutes since midnight",
                        "Calculate difference in minutes",
                        "Convert back to hours and minutes format"
                    ]
                }
            }
        ]

        return f"""You are an expert problem-solving planner. Your task is to analyze the question and break it down into clear, executable steps.

# Instructions:
1. Read the question carefully
2. Identify what needs to be found
3. Break down the solution into logical, sequential steps
4. Ensure all necessary calculations are included
5. Keep steps concise but complete

# Examples:
{cls._format_examples(examples)}

# Current Question:
{question}

# Your Response (must be valid JSON):
{{
  "reasoning": "Brief explanation of the approach",
  "steps": [
    "Step 1 description",
    "Step 2 description",
    "..."
  ]
}}"""

    @classmethod
    def get_executor_prompt(cls, question: str, plan: Dict[str, Any]) -> str:
        steps = "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan["steps"]))
        examples = [
            {
                "question": "Alice has 3 red apples and twice as many green apples as red. How many apples does she have?",
                "response": {
                    "answer": "9 apples",
                    "reasoning": "Alice has 3 red apples and 6 green apples, totaling 9 apples.",
                    "intermediate_steps": [
                        {"step": 1, "action": "Identify red apples", "result": "3 red apples"},
                        {"step": 2, "action": "Calculate green apples (2 * red)", "result": "6 green apples"},
                        {"step": 3, "action": "Add red and green apples", "result": "9 apples"}
                    ]
                }
            }
        ]

        return f"""You are a precise execution agent. Follow the plan exactly to solve the problem.

# Question:
{question}

# Plan to Execute:
{steps}

# Instructions:
1. Follow each step in order
2. Show all calculations
3. Keep track of units
4. Verify each step before proceeding

# Examples:
{cls._format_examples(examples)}

# Your Response (must be valid JSON):
{{
  "answer": "Final answer with units",
  "reasoning": "Clear, concise explanation of the solution",
  "intermediate_steps": [
    {{"step": 1, "action": "Description of action", "result": "Result of this step"}}
  ]
}}"""

    @classmethod
    def get_verifier_prompt(cls, question: str, solution: Dict[str, Any]) -> str:
        examples = [
            {
                "question": "Alice has 3 red apples and twice as many green apples as red. How many apples does she have?",
                "solution": {
                    "answer": "9 apples",
                    "reasoning": "Alice has 3 red apples and 6 green apples, totaling 9 apples.",
                    "intermediate_steps": [
                        {"step": 1, "action": "Identify red apples", "result": "3 red apples"},
                        {"step": 2, "action": "Calculate green apples (2 * red)", "result": "6 green apples"},
                        {"step": 3, "action": "Add red and green apples", "result": "9 apples"}
                    ]
                },
                "response": {
                    "is_valid": true,
                    "feedback": "Solution is correct and well-reasoned",
                    "checks": [
                        {
                            "check_name": "calculation_accuracy",
                            "passed": true,
                            "details": "2 * 3 = 6 green apples, 3 + 6 = 9 total apples"
                        },
                        {
                            "check_name": "units_consistency",
                            "passed": true,
                            "details": "All values have correct units (apples)"
                        },
                        {
                            "check_name": "reasoning_soundness",
                            "passed": true,
                            "details": "Logical flow is correct and complete"
                        }
                    ]
                }
            }
        ]

        return f"""You are a meticulous verification agent. Your task is to thoroughly validate the proposed solution.

# Question:
{question}

# Proposed Solution:
{json.dumps(solution, indent=2, ensure_ascii=False)}

# Instructions:
1. Verify all calculations independently
2. Check for logical consistency
3. Verify units and formatting
4. Look for common errors (off-by-one, unit conversion, etc.)

# Important:
- Use `true` and `false` (lowercase) for boolean values in the JSON response
- Ensure all strings are properly quoted
- The response must be valid JSON

# Examples of Good Verification:
{cls._format_examples(examples)}

# Your Response (must be valid JSON):
{{
  "is_valid": true,
  "feedback": "Brief feedback on the solution",
  "checks": [
    {{
      "check_name": "name_of_check",
      "passed": true,
      "details": "Detailed explanation of the check"
    }}
  ]
}}"""
