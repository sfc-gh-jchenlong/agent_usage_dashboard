from snowflake.snowpark import Session
import json
from evaluator_helper import EvaluatorHelper


class AnswerEvaluator:
    def __init__(self, session, db, schema, res_table, llm_model):
        self.session = session
        self.db = db
        self.schema = schema
        self.res_table = res_table
        self.llm_model = llm_model

    def get_evaluation(self, df_log, df_res=None) -> dict:
        if df_res is None:
            try: 
                df_res = self.session.table(f"{self.db}.{self.schema}.{self.res_table}")
            except Exception:
                query = f"""
                CREATE OR REPLACE TABLE {self.db}.{self.schema}.{self.res_table} (
                RECORD_ID VARCHAR(255),
                SCORE FLOAT,
                CRITERIA VARCHAR,
                SUPPORTING_EVIDENCE VARCHAR,
                JUDGE_LLM VARCHAR(255)
                )
                """
                self.session.sql(query).collect()
                df_res = self.session.table(f"{self.db}.{self.schema}.{self.res_table}")
        
        pd_eval = df_log.join(df_res, on='RECORD_ID', how='left_anti').to_pandas()
        pd_eval['GOAL_FULFILLMENT'] = pd_eval.apply(lambda row: EvaluatorHelper(self.session, self.llm_model).get_goal_fulfillment(row['MESSAGE'], row['FINAL_ANSWER']), axis=1)
        pd_eval['SCORE'] = pd_eval['GOAL_FULFILLMENT'].apply(lambda x: round(json.loads(x)['score'] / 3, 2))
        pd_eval['CRITERIA'] = pd_eval['GOAL_FULFILLMENT'].apply(lambda x: json.loads(x)['criteria'])
        pd_eval['SUPPORTING_EVIDENCE'] = pd_eval['GOAL_FULFILLMENT'].apply(lambda x: json.loads(x)['supporting_evidence'])
        pd_eval['JUDGE_LLM'] = self.llm_model
        df_eval = self.session.create_dataframe(pd_eval[['RECORD_ID', 'SCORE', 'CRITERIA', 'SUPPORTING_EVIDENCE', 'JUDGE_LLM']])
        df_eval.write.mode('append').save_as_table(f"{self.db}.{self.schema}.{self.res_table}")
        return df_eval

        
