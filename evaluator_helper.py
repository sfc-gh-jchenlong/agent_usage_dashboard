import json
from snowflake.cortex import complete, CompleteOptions
from snowflake.snowpark.functions import udf, StringType


class EvaluatorHelper:
    def __init__(self, session, llm_model):
        self.session = session
        self.llm_model = llm_model
        
    def get_goal_fulfillment(self, goal: str, answer: str) -> dict:
        """Evaluate goal fulfillment using Snowflake AI Complete structured outputs."""

        judge_prompt = f"""
            You are a meticulous and analytical GOAL FULFILLMENT evaluator.
            Your task is to assess whether the agent’s final output successfully fulfills the user’s stated goal.

            ## Inputs for Evaluation ##

            ### 1. User Goal:
            {goal}

            ### 2. Agent Output:
            {answer}

            You must assign a single numerical score from 0 to 3, where 0 is the lowest and 3 is the highest.

            ## Scoring Guidance ##
            - Score 3 (Optimal): The agent completely fulfills the user’s goal. The final output directly answers the question or performs the task correctly, completely, and in the appropriate format. All requested elements are present and accurate.  
            - Score 2: The agent mostly fulfills the goal but with minor omissions or inaccuracies. The answer is relevant and largely correct but not perfectly complete or precise. The answer is relevant and largely correct but not perfectly complete or precise.  
            - Score 1: The agent partially fulfills the goal. The output is tangentially related, incomplete, or misses key aspects of the request. The output is tangentially related, incomplete, or misses key aspects of the request.  
            - Score 0: The agent fails to fulfill the goal. The output is irrelevant, incorrect, or ignores the goal entirely. The output is irrelevant, incorrect, or ignores the goal entirely. The output is irrelevant, incorrect, or ignores the goal entirely.

            Focus only on whether the FINAL OUTPUT achieves the USER’S GOAL.
            Ignore internal reasoning, planning, or efficiency—those are handled by other metrics.

            Respond with a JSON object that matches this schema exactly:
            {{
                "criteria": "<brief restatement of the rubric you applied>",
                "supporting_evidence": "<short justification keyed to the goal and answer>",
                "score": <integer from 0 to 3>
            }}
            Do not include any additional keys or text outside of the JSON object.
            """

        response_format = {
            "type": "json",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "criteria": {"type": "string"},
                    "supporting_evidence": {"type": "string"},
                    "score": {"type": "integer"}
                },
                "required": ["criteria", "supporting_evidence", "score"],
            },
        }

        options = CompleteOptions(
            max_tokens=4096,
            temperature=0.7,
            top_p=1,
            guardrails=True,
            response_format=response_format
        )

        try:
            result = complete(
                model=self.llm_model,
                prompt=[{"role": "user", "content": judge_prompt}],
                session=self.session,
                stream=False,
                options=options,
            )
        except Exception as exc:
            fallback = {
                "criteria": "Evaluation failed",
                "supporting_evidence": f"Cortex complete error: {exc}",
                "score": 0,
            }
            return json.dumps(fallback)

        if isinstance(result, (list, tuple)):
            result = "".join(result)
        elif not isinstance(result, str):
            result = json.dumps(result)

        return result