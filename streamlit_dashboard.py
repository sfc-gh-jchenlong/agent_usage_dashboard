import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta

from snowflake.snowpark import Session
from snowflake.snowpark.context import get_active_session
import snowflake.snowpark.functions as func

from usage_analyzer import UsageAnalyzer
from trace_log_loader import TraceLogLoader
from answer_evaluator import AnswerEvaluator


st.set_page_config(page_title="Agent Usage Dashboard", layout="wide")

st.title("🤖 Agent Usage Dashboard")

st.sidebar.header("Configuration")

connection_parameters = {
    'account': st.sidebar.text_input('Account', '<your account>'),
    'user': st.sidebar.text_input('User', '<your user>'),
    'password': st.sidebar.text_input('Password', '<your password>', type='password'),
    'role': st.sidebar.text_input('Role', '<your role>'),
    'warehouse': st.sidebar.text_input('Warehouse', '<your warehouse>'),
    'database': st.sidebar.text_input('Database', '<your database>'),
    'schema': st.sidebar.text_input('Schema', '<your schema>')
}

# 1. Database, schema, and agent name selection
st.sidebar.subheader("Data Source")
source_database = st.sidebar.text_input('Source Database', 'SNOWFLAKE_INTELLIGENCE')
source_schema = st.sidebar.text_input('Source Schema', 'AGENTS')
agent_name = st.sidebar.text_input('Agent Name', 'sales_ai')

# 2. Time range selection
st.sidebar.subheader("Time Range")
default_start = datetime.now() - timedelta(days=7)
start_date = st.sidebar.date_input('Start Date', default_start)
end_date = st.sidebar.date_input('End Date', datetime.now())

st.sidebar.subheader("Evaluation Settings")
eval_threshold = st.sidebar.slider('Evaluation Threshold', 0.0, 1.0, 0.5, 0.05)
llm_model = st.sidebar.selectbox('LLM Model', ['llama3.1-70b', 'llama3.1-8b', 'mistral-large'])
res_table = st.sidebar.text_input('Results Table', 'agent_dashboard_test')

if st.sidebar.button('Load Data', type='primary'):
    with st.spinner('Loading data...'):
        try:
            session = Session.builder.configs(connection_parameters).create()
            
            log_parser = TraceLogLoader(
                session, 
                source_database, 
                source_schema, 
                agent_name, 
                start_date.strftime('%Y-%m-%d'),
                end_date.strftime('%Y-%m-%d')
            )
            df_log = log_parser.get_trace_clean()
            
            llm_analyser = AnswerEvaluator(
                session, 
                connection_parameters['database'].lower(), 
                connection_parameters['schema'].lower(), 
                res_table, 
                llm_model
            )
            df_eval = llm_analyser.get_evaluation(df_log)
            
            df_log_eval = df_log.join(df_eval, on='RECORD_ID', how='left')
            
            st.session_state['session'] = session
            st.session_state['df_log'] = df_log
            st.session_state['df_eval'] = df_eval
            st.session_state['df_log_eval'] = df_log_eval
            st.session_state['data_loaded'] = True
            
            st.success('Data loaded successfully!')
        except Exception as e:
            st.error(f'Error loading data: {str(e)}')
            st.session_state['data_loaded'] = False


if st.session_state.get('data_loaded', False):
    df_log = st.session_state['df_log']
    df_eval = st.session_state['df_eval']
    df_log_eval = st.session_state['df_log_eval']
    session = st.session_state['session']
    
    # 5. Time aggregation level selection
    st.subheader("Analysis Settings")
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        time_agg_level = st.selectbox(
            'Time Aggregation',
            [('Daily', 'd'), ('Weekly', 'w'), ('Monthly', 'm')],
            format_func=lambda x: x[0]
        )[1]
    with col2:
        chart_type = st.selectbox(
            'Chart Type',
            ['Line Chart', 'Bar Chart']
        )
    
    stat_analyser = UsageAnalyzer(
        session, 
        exclude_user_list=[], 
        time_agg_level=time_agg_level, 
        eval_threshold=eval_threshold
    )
    
    # 3. Get statistics
    df_overall, df_time, _ = stat_analyser.get_stat_all(df_log, df_eval)
    
    # 4. Display overview statistics
    st.subheader("📊 Overview Statistics")
    
    overall_stats = df_overall.to_pandas().iloc[0]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Users", int(overall_stats['USER_NUM']))
        st.metric("Total Questions", int(overall_stats['QUESTION_NUM']))
    
    with col2:
        st.metric("Median Response Time (sec)", f"{float(overall_stats['MEDIAN_RSP_TIME']) / 1000:.2f}")
        st.metric("P90 Response Time (sec)", f"{float(overall_stats['P90_RSP_TIME']) / 1000:.2f}")
    
    with col3:
        st.metric("Failed Answers", int(overall_stats['FAILED_ANS_NUM']))
        failure_rate = (overall_stats['FAILED_ANS_NUM'] / overall_stats['QUESTION_NUM'] * 100) if overall_stats['QUESTION_NUM'] > 0 else 0
        st.metric("Failure Rate", f"{failure_rate:.1f}%")
    
    with col4:
        st.metric("Total Feedback", int(overall_stats['FEEDBACK_NUM']))
        st.metric("Positive Feedback", int(overall_stats['POSITIVE_FEEDBACK_NUM']))
        if overall_stats['FEEDBACK_NUM'] > 0:
            positive_rate = overall_stats['POSITIVE_FEEDBACK_NUM'] / overall_stats['FEEDBACK_NUM'] * 100
            st.caption(f"Positive Rate: {positive_rate:.1f}%")
    
    st.divider()
    
    # 7. Display time statistics in charts
    st.subheader("📈 Trend Analysis")
    
    time_stats = df_time.to_pandas()
    
    if time_agg_level == 'd':
        time_col = 'DATE'
    elif time_agg_level == 'w':
        time_col = 'YEAR_WEEK'
    else:
        time_col = 'YEAR_MONTH'
    
    time_stats = time_stats.sort_values(time_col)
    
    time_stats['P10_RSP_TIME'] = (pd.to_numeric(time_stats['P10_RSP_TIME'], errors='coerce') / 1000).round(2)
    time_stats['P50_RSP_TIME'] = (pd.to_numeric(time_stats['P50_RSP_TIME'], errors='coerce') / 1000).round(2)
    time_stats['P90_RSP_TIME'] = (pd.to_numeric(time_stats['P90_RSP_TIME'], errors='coerce') / 1000).round(2)
    time_stats['MEDIAN_RSP_TIME'] = (pd.to_numeric(time_stats['MEDIAN_RSP_TIME'], errors='coerce') / 1000).round(2)
    
    def render_chart(data, use_container_width=True):
        if chart_type == 'Line Chart':
            st.line_chart(data, use_container_width=use_container_width)
        else:
            st.bar_chart(data, use_container_width=use_container_width)
    
    tab1, tab2, tab3 = st.tabs(["Usage Metrics", "Performance Metrics", "Quality Metrics"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            render_chart(time_stats.set_index(time_col)['QUESTION_NUM'])
            st.caption("Questions Over Time")
        with col2:
            render_chart(time_stats.set_index(time_col)['USER_NUM'])
            st.caption("Active Users Over Time")
    
    with tab2:
        render_chart(time_stats.set_index(time_col)[['P10_RSP_TIME', 'P50_RSP_TIME', 'P90_RSP_TIME']])
        st.caption("Response Time Percentiles (sec)")
    
    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            render_chart(time_stats.set_index(time_col)['FAILED_ANS_NUM'])
            st.caption("Failed Answers Over Time")
        with col2:
            feedback_data = time_stats.set_index(time_col)[['FEEDBACK_NUM', 'POSITIVE_FEEDBACK_NUM']]
            render_chart(feedback_data)
            st.caption("Feedback Over Time")
    
    st.divider()
    
    # 8. User-specific statistics
    st.subheader("👤 User-Specific Analysis")
    
    user_list = df_log_eval.select('USER_NAME').distinct().to_pandas()['USER_NAME'].tolist()
    selected_user = st.selectbox('Select User', ['All Users'] + sorted(user_list))
    
    # 9. Display user statistics
    if selected_user != 'All Users':
        user_analyser = UsageAnalyzer(
            session, 
            selected_user_list=[selected_user], 
            time_agg_level=time_agg_level, 
            eval_threshold=eval_threshold
        )
        _, _, df_user = user_analyser.get_stat_all(df_log, df_eval, user_name=selected_user)
        
        if df_user is not None:
            user_stats = df_user.to_pandas().sort_values(time_col)
            
            user_stats['MEDIAN_RSP_TIME'] = (pd.to_numeric(user_stats['MEDIAN_RSP_TIME'], errors='coerce') / 1000).round(2)
            
            col1, col2 = st.columns(2)
            
            with col1:
                render_chart(user_stats.set_index(time_col)['QUESTION_NUM'])
                st.caption(f"Questions by {selected_user}")
            
            with col2:
                render_chart(user_stats.set_index(time_col)['MEDIAN_RSP_TIME'])
                st.caption(f"Response Time (sec) by {selected_user}")
            
            col3, col4 = st.columns(2)
            
            with col3:
                render_chart(user_stats.set_index(time_col)['FAILED_ANS_NUM'])
                st.caption(f"Failed Answers by {selected_user}")
            
            with col4:
                feedback_data = user_stats.set_index(time_col)[['FEEDBACK_NUM', 'POSITIVE_FEEDBACK_NUM']]
                render_chart(feedback_data)
                st.caption(f"Feedback by {selected_user}")
        else:
            st.info(f"No data available for user: {selected_user}")
    
    st.divider()
    
    # 10. Display detailed log data in a table
    st.subheader("📋 Detailed Logs")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        filter_user = st.multiselect('Filter by User', user_list)
    with col2:
        show_failed_only = st.checkbox('Show Failed Only')
    with col3:
        show_feedback_only = st.checkbox('Show Feedback Only')
    
    filtered_df = df_log_eval
    if filter_user:
        filtered_df = filtered_df.filter(func.col('USER_NAME').isin(filter_user))
    if show_failed_only:
        filtered_df = filtered_df.filter(func.col('SCORE') <= eval_threshold)
    if show_feedback_only:
        filtered_df = filtered_df.filter(func.col('IS_POSITIVE').is_not_null())
    
    display_columns = [
        'TIMESTAMP', 'USER_NAME', 'MESSAGE', 'FINAL_ANSWER', 
        'RESPONSE_TIME_MS', 'SCORE', 'REASON', 'IS_POSITIVE', 'FEEDBACK_MESSAGE'
    ]
    
    available_columns = [col for col in display_columns if col in filtered_df.columns]
    
    log_data = filtered_df.select(available_columns).to_pandas()
    
    if 'RESPONSE_TIME_MS' in log_data.columns:
        log_data['RESPONSE_TIME_SEC'] = (pd.to_numeric(log_data['RESPONSE_TIME_MS'], errors='coerce') / 1000).round(2)
        cols = [col for col in log_data.columns if col != 'RESPONSE_TIME_MS']
        log_data = log_data[cols]
    
    st.dataframe(
        log_data,
        use_container_width=True,
        height=400,
        column_config={
            "TIMESTAMP": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm:ss"),
            "RESPONSE_TIME_SEC": st.column_config.NumberColumn("Response Time (sec)", format="%.2f"),
            "SCORE": st.column_config.NumberColumn("Score", format="%.2f"),
            "IS_POSITIVE": st.column_config.CheckboxColumn("Positive Feedback"),
        }
    )
    
    csv = log_data.to_csv(index=False)
    st.download_button(
        label="Download Data as CSV",
        data=csv,
        file_name=f"agent_logs_{agent_name}_{start_date}_{end_date}.csv",
        mime="text/csv",
    )

else:
    st.info("👈 Please configure the settings in the sidebar and click 'Load Data' to start.")