# app.py
# 导入需要的库
import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.plot import plot_plotly
import plotly.graph_objs as go
import io  # 用于生成内存中的文件
from datetime import datetime  # 用于生成报告时间戳

# 新增 statsforecast 相关导入
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

# --- 页面配置 ---
st.set_page_config(page_title="电力负荷预测系统", page_icon="⚡", layout="wide")

# --- 自定义样式 ---
st.markdown("""
    <style>
    /* 醒目标题渐变样式 */
    .big-title {
        font-size: 3.5rem !important;
        font-weight: 800 !important;
        background: linear-gradient(90deg, #2E86C1, #AED6F1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    /* 页脚样式 */
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: transparent;
        color: #5D6D7E;
        text-align: center;
        padding: 10px;
        font-size: 0.9rem;
        z-index: 100;
    }
    /* 侧边和主内容微调 */
    .stMetric {
        background-color: #1C232D;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #2E86C1;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 标题 ---
st.markdown('<h1 class="big-title">配电网负荷预测与优化调度软件</h1>', unsafe_allow_html=True)
st.markdown("---")

# --- 侧边栏配置 ---
st.sidebar.header("配置面板")

# 1. 文件上传
uploaded_file = st.sidebar.file_uploader("上传历史负荷数据 (CSV)", type=['csv'])
if uploaded_file is not None:
    data_source = uploaded_file
else:
    data_source = 'data.csv'
    st.sidebar.info("使用默认示例数据 (data.csv)")

# 2. 模型选择 (新加)
model_type = st.sidebar.selectbox(
    "选择预测模型", 
    ["Prophet (默认)", "StatsForecast (更快更准)"],
    index=0
)

# 3. 示例数据加载 (新加)
st.sidebar.subheader("数据源选择")
load_example_btn = st.sidebar.button("加载国内示例数据 (天池格式)")

# 4. 模型参数调节 (仅限 Prophet)
if "Prophet" in model_type:
    st.sidebar.subheader("Prophet 参数微调")
    seasonality_scale = st.sidebar.slider(
        "季节性强度 (Seasonality Scale)", 
        0.01, 10.0, 1.0, 0.1,
        help="控制季节性成分的灵活性。值越大，模型越能捕捉复杂的季节性波动。"
    )
    changepoint_scale = st.sidebar.slider(
        "趋势灵活性 (Changepoint Scale)", 
        0.001, 0.5, 0.05, 0.001,
        help="控制趋势变化的灵活性。值越大，趋势越容易适应历史数据的变化。"
    )
else:
    seasonality_scale = 1.0  # 占位符
    changepoint_scale = 0.05

# 5. 阈值滑块 (范围调大适配国内)
threshold = st.sidebar.slider("设定负荷安全阈值 (MW)", 300, 15000, 10000, 100)

# 6. 极端场景模拟 (汇报亮点)
st.sidebar.subheader("🚀 极端场景模拟")
enable_simulation = st.sidebar.checkbox("开启极端场景模拟", help="模拟热浪、寒潮等导致的突然用电高峰")
if enable_simulation:
    sim_factor = st.sidebar.slider("负荷变动系数", 0.8, 1.5, 1.2, 0.05, help="预测结果将乘以该系数。>1 代表负荷激增，<1 代表负荷下降。")
else:
    sim_factor = 1.0

# 7. 开始按钮
start_btn = st.sidebar.button("开始预测")

@st.cache_data
def preprocess_data(df):
    """
    智能预处理：自动识别列名、转换格式、清洗、重采样、3-Sigma 抗噪
    """
    # 1. 自动识别列名并映射
    time_cols = ['时间', 'date', 'timestamp', 'time', 'ds']
    load_cols = ['负荷', 'actual_load', 'power', 'active_power', 'load', '实际负荷', 'y']
    
    new_cols = {}
    for col in df.columns:
        if any(keyword in col.lower() for keyword in time_cols):
            new_cols[col] = 'ds'
        elif any(keyword in col.lower() for keyword in load_cols):
            new_cols[col] = 'y'
    
    if 'ds' not in new_cols.values() or 'y' not in new_cols.values():
        raise ValueError("无法识别时间列或负荷列，请确保CSV包含'时间'和'负荷'等关键词。")
    
    df = df.rename(columns=new_cols)
    df = df[['ds', 'y']].copy()
    df['ds'] = pd.to_datetime(df['ds'])
    df['y'] = pd.to_numeric(df['y'], errors='coerce')
    
    # 清理：排序、去重、填补缺失
    df = df.sort_values('ds').drop_duplicates(subset=['ds'])
    df = df.dropna(subset=['ds'])
    
    # 归一化为小时级
    df.set_index('ds', inplace=True)
    df = df.resample('H').mean()
    
    # --- 3-Sigma 异常值检测与修复 ---
    mu = df['y'].mean()
    std = df['y'].std()
    if std > 0:
        boundary = 3 * std
        is_outlier = (df['y'] - mu).abs() > boundary
        if is_outlier.any():
            # 这里虽然在缓存函数内不能直接 st.write，但我们可以记录处理日志
            df.loc[is_outlier, 'y'] = np.nan
    
    # 插值填补 y 的缺失（含异常值留下的空位）
    df['y'] = df['y'].interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
    df = df.reset_index()
    
    return df

@st.cache_data
def run_prophet_eval(df, s_scale, c_scale):
    """回测评估 Prophet (缓存)"""
    train_df = df[:-24].copy()
    test_df = df[-24:].copy()
    m = Prophet(seasonality_prior_scale=s_scale, changepoint_prior_scale=c_scale)
    m.fit(train_df)
    future = m.make_future_dataframe(periods=24, freq='H')
    fcst = m.predict(future).tail(24)
    mae = np.mean(np.abs(test_df['y'].values - fcst['yhat'].values))
    rmse = np.sqrt(np.mean((test_df['y'].values - fcst['yhat'].values)**2))
    return mae, rmse

@st.cache_data
def run_stats_eval(df):
    """回测评估 StatsForecast (缓存)"""
    train_df = df[:-24].copy()
    test_df = df[-24:].copy()
    sf_train = train_df.copy()
    sf_train['unique_id'] = 'load'
    sf = StatsForecast(models=[AutoARIMA(season_length=24)], freq='H')
    sf.fit(sf_train)
    fcst = sf.forecast(h=24)
    mae = np.mean(np.abs(test_df['y'].values - fcst['AutoARIMA'].values))
    rmse = np.sqrt(np.mean((test_df['y'].values - fcst['AutoARIMA'].values)**2))
    return mae, rmse

@st.cache_data
def get_final_prophet_fcst(df, s_scale, c_scale):
    """最终 Prophet 预测与分量拆解 (缓存)"""
    m = Prophet(seasonality_prior_scale=s_scale, changepoint_prior_scale=c_scale, interval_width=0.95)
    m.fit(df)
    future = m.make_future_dataframe(periods=24*7, freq='H')
    fcst_full = m.predict(future)
    # 提取需要的列减少缓存压力
    forecast = fcst_full[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
    trend_data = fcst_full[['ds', 'trend']]
    # 仅保留未来部分用于分量展示统计
    future_data = fcst_full[fcst_full['ds'] > df['ds'].max()].copy()
    return forecast, trend_data, future_data

@st.cache_data
def get_final_stats_fcst(df):
    """最终 StatsForecast 预测与模拟分量 (缓存)"""
    sf_df = df.copy()
    sf_df['unique_id'] = 'load'
    sf = StatsForecast(models=[AutoARIMA(season_length=24)], freq='H')
    sf.fit(sf_df)
    fcst_sf = sf.forecast(h=24*7, level=[95])
    
    forecast = pd.DataFrame({
        'ds': fcst_sf['ds'],
        'yhat': fcst_sf['AutoARIMA'],
        'yhat_lower': fcst_sf['AutoARIMA-lo-95'],
        'yhat_upper': fcst_sf['AutoARIMA-hi-95']
    })
    
    # 模拟分量
    trend_data = pd.DataFrame({'ds': forecast['ds'], 'trend': forecast['yhat'].rolling(24, center=True).mean().fillna(method='bfill').fillna(method='ffill')})
    future_data = forecast.copy()
    return forecast, trend_data, future_data

# --- 主逻辑 ---

# 统一判断数据源
if load_example_btn:
    data_source = 'complete_data.csv'
    st.sidebar.success("已切换到国内示例数据")
    start_btn = True

if start_btn:
    try:
        # --- 1. 加载与展示数据 ---
        st.subheader("1. 历史数据分析")
        
        raw_df = pd.read_csv(data_source)
        # 使用缓存的预处理
        df = preprocess_data(raw_df)
        
        # 统计指标展示
        max_load = df['y'].max()
        min_load = df['y'].min()
        avg_load = df['y'].mean()

        col1, col2, col3 = st.columns(3)
        col1.metric("历史最高负荷", f"{max_load:.2f} MW")
        col2.metric("历史最低负荷", f"{min_load:.2f} MW")
        col3.metric("历史平均负荷", f"{avg_load:.2f} MW")

        # --- 2. 模型训练与误差评估 ---
        with st.spinner('正在加速计算中...'):
            # 调用缓存的评估函数
            mae_prophet, rmse_prophet = run_prophet_eval(df, seasonality_scale, changepoint_scale)
            mae_sf, rmse_sf = run_stats_eval(df)
            
            if "Prophet" in model_type:
                current_mae, current_rmse = mae_prophet, rmse_prophet
                other_mae, other_rmse = mae_sf, rmse_sf
                current_name, other_name = "Prophet", "StatsForecast"
            else:
                current_mae, current_rmse = mae_sf, rmse_sf
                other_mae, other_rmse = mae_prophet, rmse_prophet
                current_name, other_name = "StatsForecast", "Prophet"
            
            improvement = (other_mae - current_mae) / other_mae * 100
            
            # --- 执行最终预测 ---
            if "Prophet" in model_type:
                forecast, trend_data, future_data = get_final_prophet_fcst(df, seasonality_scale, changepoint_scale)
                weekly_data = future_data.copy()
                weekly_data['weekday'] = weekly_data['ds'].dt.day_name()
                daily_data = future_data.copy()
                daily_data['hour'] = daily_data['ds'].dt.hour
            else:
                forecast, trend_data, future_data = get_final_stats_fcst(df)
                weekly_data = future_data.copy()
                weekly_data['weekday'] = weekly_data['ds'].dt.day_name()
                daily_data = future_data.copy()
                daily_data['hour'] = daily_data['ds'].dt.hour
            
            # --- 应用极端场景模拟系数 ---
            if enable_simulation and sim_factor != 1.0:
                for col in ['yhat', 'yhat_lower', 'yhat_upper']:
                    forecast[col] *= sim_factor
                # 同时调整分量显示 (简单起见也进行缩放)
                trend_data['trend'] *= sim_factor
                weekly_data['yhat'] *= sim_factor
                daily_data['yhat'] *= sim_factor

            # 统一创建绘图对象 (手动创建以支持缓存数据的高速渲染)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df['ds'], y=df['y'], name='历史负荷', line=dict(color='#2E86C1')))
            fig.add_trace(go.Scatter(
                x=forecast['ds'].tolist() + forecast['ds'].tolist()[::-1],
                y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(46, 134, 193, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo="skip",
                showlegend=True,
                name='95% 置信区间'
            ))
            fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name='预测负荷', line=dict(color='#27AE60', width=3)))

        st.success("预测完成！")
        if enable_simulation:
            st.warning(f"⚠️ **当前处于极端场景模拟模式** (负荷系数: {sim_factor:.2f})")
        
        # 计算相比另一个模型的误差改善情况
        improvement = ((other_mae - current_mae) / other_mae) * 100
        trend_text = "低" if improvement > 0 else "高"
        color = "green" if improvement > 0 else "red"
        
        # 显示模型误差对比
        st.info(f"📊 **当前模型：{current_name}**")
        col_err1, col_err2 = st.columns(2)
        col_err1.write(f"预测误差 MAE: **{current_mae:.2f} MW**")
        col_err2.write(f"预测误差 RMSE: **{current_rmse:.2f}**")
        st.markdown(f"*(误差水平比 {other_name} {trend_text} **{abs(improvement):.1f}%**)*")

        # --- 3. 可视化展示 ---
        st.subheader("2. 负荷预测曲线 & 阈值检测")
        
        x_min = df['ds'].min()
        x_max = forecast['ds'].max()
        
        fig.add_shape(
            type="line",
            x0=x_min, y0=threshold,
            x1=x_max, y1=threshold,
            line=dict(color="#E74C3C", width=3, dash="dashdot"),
        )
        
        fig.update_layout(
            title=f"未来7天负荷预测趋势 ({'⚠️ 极端场景模拟 ' if enable_simulation else ''}使用 {current_name} 模型)",
            xaxis_title="时间",
            yaxis_title="负荷 (MW)",
            height=600,
            hovermode='x unified',
            template="plotly_dark"
        )
        
        st.plotly_chart(fig, use_container_width=True)

        # --- 深度洞察：分量拆解 ---
        with st.expander("🔍 深度洞察：负荷预测分量拆解"):
            st.markdown("通过将预测负荷拆解为不同维度，帮助您理解波动的内在逻辑。")
            
            c_col1, c_col2 = st.columns(2)
            
            with c_col1:
                # 1. 趋势分析
                fig_trend = go.Figure()
                fig_trend.add_trace(go.Scatter(x=trend_data['ds'], y=trend_data['trend'], name='长期趋势', line=dict(color='#F1C40F')))
                fig_trend.update_layout(title="长期趋势 (Trend)", height=300, margin=dict(l=20, r=20, t=40, b=20), template="plotly_dark")
                st.plotly_chart(fig_trend, use_container_width=True)
                
            with c_col2:
                # 2. 周季节性
                week_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                week_avg = weekly_data.groupby('weekday')['yhat'].mean().reindex(week_order)
                fig_weekly = go.Figure()
                fig_weekly.add_trace(go.Bar(x=week_avg.index, y=week_avg.values, marker_color='#3498DB'))
                fig_weekly.update_layout(title="周周期规律 (Weekly)", height=300, margin=dict(l=20, r=20, t=40, b=20), template="plotly_dark")
                st.plotly_chart(fig_weekly, use_container_width=True)
            
            # 3. 日季节性 (跨度较大，单独一行)
            daily_avg = daily_data.groupby('hour')['yhat'].mean()
            fig_daily = go.Figure()
            fig_daily.add_trace(go.Scatter(x=daily_avg.index, y=daily_avg.values, mode='lines+markers', line=dict(color='#27AE60')))
            fig_daily.update_layout(
                title="日周期（24小时）典型规律",
                xaxis=dict(tickmode='linear', tick0=0, dtick=2),
                height=350, margin=dict(l=20, r=20, t=40, b=20),
                template="plotly_dark"
            )
            st.plotly_chart(fig_daily, use_container_width=True)

        # --- 4. 优化调度建议方案 ---
        st.subheader("3. 优化调度建议方案")
        
        # 只看未来7天的预测
        future_forecast = forecast.tail(24*7).copy()
        overload = future_forecast[future_forecast['yhat'] > threshold].copy()
        
        if not overload.empty:
            st.warning(f"检测到 {len(overload)} 个时间点负荷超过阈值 ({threshold} MW)，建议执行削峰调度。")
            
            # 计算相关数值并生成建议文字
            overload['超限量 (MW)'] = overload['yhat'] - threshold
            overload['调度建议'] = overload['超限量 (MW)'].apply(
                lambda x: f"峰时削减 {x:.2f} MW，建议转移储能或需求侧响应"
            )
            
            # 整理显示表格
            display_table = overload[['ds', 'yhat', '超限量 (MW)', '调度建议']]
            display_table.columns = ['时间', '预测负荷 (MW)', '超限量 (MW)', '调度建议']
            
            # 展示数据框，支持排序和交互
            st.dataframe(
                display_table.style.format({
                    '预测负荷 (MW)': '{:.2f}', 
                    '超限量 (MW)': '{:.2f}'
                }),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("✅ 系统安全：未来7天预测负荷均在阈值范围内，无需特殊调度。")
            st.info("💡 负荷在安全范围内，无需调度。")
            # 即使没有超限，也创建一个带列名的空表
            display_table = pd.DataFrame(columns=['时间', '预测负荷 (MW)', '超限量 (MW)', '调度建议'])

        # --- 5. 导出调度报告 ---
        st.subheader("4. 导出调度报告")
        export_col1, export_col2 = st.columns(2)
        
        with export_col1:
            report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            csv_buffer = io.StringIO()
            csv_buffer.write("配电网负荷预测与优化调度报告\n")
            csv_buffer.write(f"生成时间: {report_time}\n")
            csv_buffer.write(f"预测模型: {current_name}\n")
            if enable_simulation:
                csv_buffer.write(f"场景模式: 极端场景模拟 (变动系数: {sim_factor:.2f})\n")
            else:
                csv_buffer.write("场景模式: 常规模式\n")
            csv_buffer.write(f"MAE评估误差: {current_mae:.2f} MW\n")
            csv_buffer.write(f"RMSE评估误差: {current_rmse:.2f}\n")
            csv_buffer.write(f"安全阈值: {threshold} MW\n\n")
            
            csv_buffer.write("=== 历史数据统计 ===\n")
            csv_buffer.write(f"最高负荷, {max_load:.2f} MW\n")
            csv_buffer.write(f"最低负荷, {min_load:.2f} MW\n")
            csv_buffer.write(f"平均负荷, {avg_load:.2f} MW\n\n")
            
            csv_buffer.write("=== 优化调度建议 ===\n")
            if not overload.empty:
                # 导出所有列
                overload.to_csv(csv_buffer, index=False)
            else:
                csv_buffer.write("未来7天预测负荷均在安全范围内，无需调度。\n")
            
            st.download_button(
                label="📊 下载完整CSV报告",
                data=csv_buffer.getvalue().encode('utf-8-sig'),
                file_name=f"调度报告_{current_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                help="下载包含模型误差、历史统计和所有调度建议的CSV文件"
            )
        
        with export_col2:
            img_bytes = fig.to_image(format="png", width=1200, height=600, scale=2)
            st.download_button(
                label="📈 下载预测图表",
                data=img_bytes,
                file_name=f"预测曲线_{current_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png"
            )

    except Exception as e:
        st.error(f"发生错误: {e}")
        st.info("提示：StatsForecast 需要至少 2 倍于季节长度 (2 * 24 = 48条) 的历史数据。请确保上传的数据量足够。")

# --- 页脚 ---
st.markdown('<div class="footer">2026配电网负荷预测系统 © W</div>', unsafe_allow_html=True)
