import snowflake.snowpark.functions as func


class UsageAnalyzer:
    def __init__(self, session, selected_user_list=[], exclude_user_list=[], time_agg_level='d', eval_threshold=0.5):
        self.session = session
        self.selected_user_list = selected_user_list  # if empty use all users by default
        self.exclude_user_list = exclude_user_list  # if empty use all users by default
        self.time_agg_level = time_agg_level  # valid values d/w/m for daily/weekly/monthly
        self.eval_threshold = eval_threshold
        
    def get_stat_all(self, df_log, df_eval, user_name=None):
        df_log_eval = self.get_log_eval(df_log, df_eval)
        df_overall = self.get_overview(df_log_eval)
        df_time = self.get_time_stat(df_log_eval)
        if user_name is not None and user_name in self.selected_user_list:
            df_user = self.get_user_stat(df_log_eval, user_name)
        else:
            df_user = None
        return df_overall, df_time, df_user
        
    def get_log_eval(self, df_log, df_eval):
        if len(self.exclude_user_list) > 0:
            df_log = df_log.filter(~func.col('USER_NAME').isin(self.exclude_user_list))
        df_log_eval = df_log.join(df_eval, on='RECORD_ID', how='left')
        return df_log_eval
        
    def get_overview(self, df_log):
        df_stat = df_log.agg(func.countDistinct('USER_NAME').alias('user_num'), 
                             func.countDistinct('RECORD_ID').alias('question_num'),
                             func.avg('RESPONSE_TIME_MS').alias('median_rsp_time'),
                             func.call_function("APPROX_PERCENTILE", func.col("RESPONSE_TIME_MS"), func.lit(0.10)).alias("p10_rsp_time"),
                             func.call_function("APPROX_PERCENTILE", func.col("RESPONSE_TIME_MS"), func.lit(0.50)).alias("p50_rsp_time"),
                             func.call_function("APPROX_PERCENTILE", func.col("RESPONSE_TIME_MS"), func.lit(0.90)).alias("p90_rsp_time"),
                             func.sum(func.iff(func.col('SCORE') <= self.eval_threshold, 1, 0)).alias('failed_ans_num'),
                             func.sum(func.iff(func.col('IS_POSITIVE').is_not_null(), 1, 0)).alias('feedback_num'),
                             func.sum(func.iff(func.col('IS_POSITIVE') == True, 1, 0)).alias('positive_feedback_num'))
        return df_stat
        
    def get_time_stat(self, df_log):
        if self.time_agg_level == 'd':
            time_col = 'DATE'
        elif self.time_agg_level == 'w':
            time_col = 'YEAR_WEEK'
        else:
            time_col = 'YEAR_MONTH'

        if len(self.selected_user_list) > 0:
            df_log = df_log.filter(func.col('USER_NAME').isin(self.selected_user_list))
            
        df_stat = df_log.groupBy(time_col).agg(
            func.countDistinct('USER_NAME').alias('user_num'), 
            func.countDistinct('RECORD_ID').alias('question_num'),
            func.avg('RESPONSE_TIME_MS').alias('median_rsp_time'),
            func.call_function("APPROX_PERCENTILE", func.col("RESPONSE_TIME_MS"), func.lit(0.10)).alias("p10_rsp_time"),
            func.call_function("APPROX_PERCENTILE", func.col("RESPONSE_TIME_MS"), func.lit(0.50)).alias("p50_rsp_time"),
            func.call_function("APPROX_PERCENTILE", func.col("RESPONSE_TIME_MS"), func.lit(0.90)).alias("p90_rsp_time"),
            func.sum(func.iff(func.col('SCORE') <= self.eval_threshold, 1, 0)).alias('failed_ans_num'),
            func.sum(func.iff(func.col('IS_POSITIVE').is_not_null(), 1, 0)).alias('feedback_num'),
            func.sum(func.iff(func.col('IS_POSITIVE') == True, 1, 0)).alias('positive_feedback_num'))
        return df_stat

    def get_user_stat(self, df_log, user_name):
        if self.time_agg_level == 'd':
            time_col = 'DATE'
        elif self.time_agg_level == 'w':
            time_col = 'YEAR_WEEK'
        else:
            time_col = 'YEAR_MONTH'

        df_stat = df_log.filter(func.col('USER_NAME') == user_name).groupBy(time_col).agg(
            func.countDistinct('RECORD_ID').alias('question_num'),
            func.avg('RESPONSE_TIME_MS').alias('median_rsp_time'),
            func.call_function("APPROX_PERCENTILE", func.col("RESPONSE_TIME_MS"), func.lit(0.10)).alias("p10_rsp_time"),
            func.call_function("APPROX_PERCENTILE", func.col("RESPONSE_TIME_MS"), func.lit(0.50)).alias("p50_rsp_time"),
            func.call_function("APPROX_PERCENTILE", func.col("RESPONSE_TIME_MS"), func.lit(0.90)).alias("p90_rsp_time"),
            func.sum(func.iff(func.col('SCORE') <= self.eval_threshold, 1, 0)).alias('failed_ans_num'),
            func.sum(func.iff(func.col('IS_POSITIVE').is_not_null(), 1, 0)).alias('feedback_num'),
            func.sum(func.iff(func.col('IS_POSITIVE') == True, 1, 0)).alias('positive_feedback_num'))
        return df_stat
