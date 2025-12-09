import pandas as pd
import snowflake.snowpark.functions as func


class TraceLogLoader:
    def __init__(self, session, db, schema, agent, start_dt=None, end_dt=None):
        self.session = session
        self.db = db
        self.schema = schema
        self.agent = agent
        self.start_dt = start_dt
        self.end_dt = end_dt

    def get_trace_clean(self):
        df_raw = self.get_trace_raw()
        df_trace = self.get_id(df_raw)
        df_request = self.parse_request(df_trace)
        df_feedback = self.get_feedback(df_trace)
        df_clean = df_request.join(df_feedback, on='RECORD_ID', how='left')
        df_clean = self.get_time_dim(df_clean)
        return df_clean
        
    def get_trace_raw(self):
        query = f"""
        SELECT *
        FROM TABLE(
          SNOWFLAKE.LOCAL.GET_AI_OBSERVABILITY_EVENTS(
            '{self.db}',
            '{self.schema}',
            '{self.agent}',
            'CORTEX AGENT'
          ))
        """
        df_trace = self.session.sql(query)
        if self.start_dt is not None:
            df_trace = df_trace.filter(func.col('TIMESTAMP') > self.start_dt)

        if self.end_dt is not None:
            df_trace = df_trace.filter(func.col('TIMESTAMP') <= self.end_dt)        
        
        return df_trace

    def get_id(self, df_trace):
        df_trace = df_trace.withColumn('RECORD_ID', func.col('RECORD_ATTRIBUTES')["ai.observability.record_id"].cast('VARCHAR(255)'))
        df_trace = df_trace.withColumn('TRACE_ID', func.col('TRACE')["trace_id"].cast('VARCHAR(255)'))
        df_trace = df_trace.withColumn('THRED_ID', func.col('RECORD_ATTRIBUTES')["snow.ai.observability.agent.thread_id"].cast('VARCHAR(255)'))
        df_trace = df_trace.withColumn('USER_ID', func.col('RESOURCE_ATTRIBUTES')["snow.user.id"].cast('VARCHAR(255)'))
        df_trace = df_trace.withColumn('USER_NAME', func.col('RESOURCE_ATTRIBUTES')["snow.user.name"].cast('VARCHAR(255)'))
        return df_trace
        
    def parse_request(self, df_trace):
        df_request = df_trace.filter((func.col('VALUE').is_not_null()) & (func.col('RECORD')['name'] == 'CORTEX_AGENT_REQUEST'))
        df_request = df_request.withColumn('MESSAGE', func.col('VALUE')[ "snow.ai.observability.request_body"][ "messages"][0]["content"][0]["text"].cast('VARCHAR'))
        df_request = df_request.withColumn('RESPONSE', func.parse_json(func.col('VALUE')["snow.ai.observability.response"])["content"])
        df_request = df_request.withColumn('RESPONSE_TIME_MS', func.parse_json(func.col('VALUE')["snow.ai.observability.response_time_ms"]))
        df_request = df_request.withColumn('FINAL_ANSWER', 
                                           func.iff(func.array_size(func.col("RESPONSE")) > 0,
                                            func.get(func.col("RESPONSE"), func.array_size(func.col("RESPONSE")) - func.lit(1))["text"],
                                            func.lit(None)))
        df_request = df_request.drop('START_TIMESTAMP', 'TRACE', 'RECORD_TYPE', 'RECORD')
        return df_request
        
    def get_feedback(self, df_trace):
        df_feedback = df_trace.filter((func.col('VALUE').is_not_null()) & (func.col('RECORD')['name'] == 'CORTEX_AGENT_FEEDBACK'))
        df_feedback = df_feedback.withColumn('FEEDBACK_MESSAGE', func.col('VALUE')["feedback_message"])
        df_feedback = df_feedback.withColumn('IS_POSITIVE', func.col('VALUE')["positive"])
        return df_feedback.select('RECORD_ID', 'FEEDBACK_MESSAGE', 'IS_POSITIVE')

    def get_time_dim(self, df_trace):
        cols = [c for c in df_trace.columns]
        df_trace = df_trace.select(
            cols + [func.to_date(func.col('TIMESTAMP')).alias('date'),
            func.date_part("week",  func.col("TIMESTAMP")).alias('week_of_year'),   # 1–53
            func.date_part("month", func.col("TIMESTAMP")).alias('month_num'),      # 1–12
            func.date_part("year",  func.col("TIMESTAMP")).alias('year_num')]
        )
        df_trace = df_trace.withColumn('year_month', 
                                       func.concat(func.to_char(func.col('year_num')), 
                                                   func.lit('-'),
                                                   func.to_char(func.col('month_num'))))
        df_trace = df_trace.withColumn('year_week', 
                                       func.concat(func.to_char(func.col('year_num')), 
                                                   func.lit('-'),
                                                   func.to_char(func.col('week_of_year'))))
        return df_trace.drop('week_of_year', 'month_num', 'year_num')


if __name__ == "__main__":
    from snowflake.snowpark.context import get_active_session
    session = get_active_session()
    trace_log_loader = TraceLogLoader(session, 'DATABASE', 'SCHEMA', 'AGENT')
    df_trace = trace_log_loader.get_trace_clean()
    print(df_trace.show())
