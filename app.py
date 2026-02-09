# app.py
# 导入需要的库
import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly
import plotly.graph_objs as go
import io  # 用于生成内存中的文件
from datetime import datetime  # 用于生成报告时间戳

# --- 页面配置 ---
st.set_page_config(page_title="电力负荷预测系统", layout="wide")

# --- 标题 ---
st.title("配电网负荷预测与优化调度软件")
st.markdown("---")

# --- 侧边栏配置 ---
st.sidebar.header("配置面板")

# 1. 文件上传
uploaded_file = st.sidebar.file_uploader("上传历史负荷数据 (CSV)", type=['csv'])
if uploaded_file is not None:
    # 如果用户上传了文件，就用用户的文件
    data_source = uploaded_file
else:
    # 否则默认使用本地的 data.csv
    data_source = 'data.csv'
    st.sidebar.info("使用默认示例数据 (data.csv)")

# 2. 阈值滑块
# 范围 300 - 600，默认 400，步长 10
threshold = st.sidebar.slider("设定负荷安全阈值 (MW)", 300, 600, 400, 10)

# 3. 开始按钮
start_btn = st.sidebar.button("开始预测")

# --- 主逻辑 ---

if start_btn:
    try:
        # --- 1. 加载与展示数据 ---
        st.subheader("1. 历史数据分析")
        
        # 读取数据
        df = pd.read_csv(data_source, parse_dates=['ds'])
        
        # 计算统计指标
        max_load = df['y'].max()
        min_load = df['y'].min()
        avg_load = df['y'].mean()

        # 使用 Streamlit 的列布局来展示指标
        col1, col2, col3 = st.columns(3)
        col1.metric("历史最高负荷", f"{max_load:.2f} MW")
        col2.metric("历史最低负荷", f"{min_load:.2f} MW")
        col3.metric("历史平均负荷", f"{avg_load:.2f} MW")

        # --- 2. 预测模型 ---
        with st.spinner('正在训练模型并进行预测，请稍候...'):
            # 初始化并训练模型
            model = Prophet()
            model.fit(df)
            
            # 预测未来7天
            future = model.make_future_dataframe(periods=24*7, freq='H')
            forecast = model.predict(future)
        
        st.success("预测完成！")

        # --- 3. 可视化展示 ---
        st.subheader("2. 负荷预测曲线 & 阈值检测")
        
        # 生成 Plotly 图表
        fig = plot_plotly(model, forecast)
        
        # 添加红色阈值线
        # 获取预测结果的时间范围
        x_min = forecast['ds'].min()
        x_max = forecast['ds'].max()
        
        fig.add_shape(
            type="line",
            x0=x_min, y0=threshold,
            x1=x_max, y1=threshold,
            line=dict(color="Red", width=3, dash="dashdot"),
        )
        
        # 更新图表布局
        fig.update_layout(
            title="未来7天负荷预测趋势 (红线为安全阈值)",
            xaxis_title="时间",
            yaxis_title="负荷 (MW)",
            height=600
        )
        
        # 在 Streamlit 中显示图表
        st.plotly_chart(fig, use_container_width=True)

        # --- 4. 优化调度方案 ---
        st.subheader("3. 优化调度建议方案")
        
        # 筛选未来7天的数据
        future_forecast = forecast.tail(24*7).copy()
        
        # 找出超限点
        overload = future_forecast[future_forecast['yhat'] > threshold].copy()
        
        if not overload.empty:
            st.warning(f"检测到 {len(overload)} 个时间点负荷超过阈值 ({threshold} MW)，建议执行削峰调度。")
            
            # 计算削减量
            overload['削减建议 (MW)'] = overload['yhat'] - threshold
            overload['预测负荷 (MW)'] = overload['yhat']
            
            # 整理表格显示的列
            display_table = overload[['ds', '预测负荷 (MW)', '削减建议 (MW)']]
            # 重命名列更友好
            display_table.columns = ['时间', '预测负荷 (MW)', '建议削减量 (MW)']
            
            # 格式化一下数字
            st.dataframe(display_table.style.format({
                '预测负荷 (MW)': '{:.2f}', 
                '建议削减量 (MW)': '{:.2f}'
            }))
        else:
            st.success("✅ 系统安全：未来7天预测负荷均在阈值范围内，无需特殊调度。")
            # 即使没有超限，也创建一个空的调度表用于导出
            overload = pd.DataFrame(columns=['时间', '预测负荷 (MW)', '建议削减量 (MW)'])

        # --- 5. 导出调度报告 ---
        st.subheader("4. 导出调度报告")
        st.markdown("点击下方按钮下载完整报告：")
        
        # 创建两列布局放置下载按钮
        export_col1, export_col2 = st.columns(2)
        
        # --- 导出CSV报告 ---
        with export_col1:
            # 生成报告时间戳
            report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # 创建完整的CSV报告内容
            csv_buffer = io.StringIO()
            
            # 写入报告标题和时间
            csv_buffer.write("配电网负荷预测与优化调度报告\n")
            csv_buffer.write(f"生成时间: {report_time}\n")
            csv_buffer.write(f"安全阈值: {threshold} MW\n\n")
            
            # 写入历史统计
            csv_buffer.write("=== 历史数据统计 ===\n")
            csv_buffer.write(f"历史最高负荷, {max_load:.2f} MW\n")
            csv_buffer.write(f"历史最低负荷, {min_load:.2f} MW\n")
            csv_buffer.write(f"历史平均负荷, {avg_load:.2f} MW\n\n")
            
            # 写入调度建议
            csv_buffer.write("=== 优化调度建议 ===\n")
            if not overload.empty:
                csv_buffer.write(f"共检测到 {len(overload)} 个超限时间点\n")
                # 将调度建议表格写入
                overload_export = overload[['ds', 'yhat']].copy()
                overload_export.columns = ['时间', '预测负荷(MW)']
                overload_export['建议削减量(MW)'] = overload_export['预测负荷(MW)'] - threshold
                overload_export.to_csv(csv_buffer, index=False)
            else:
                csv_buffer.write("未来7天预测负荷均在安全范围内，无需调度。\n")
            
            # 获取CSV内容
            csv_content = csv_buffer.getvalue()
            
            # 创建下载按钮
            st.download_button(
                label="📊 下载CSV报告",
                data=csv_content.encode('utf-8-sig'),  # 使用UTF-8 BOM确保Excel正确显示中文
                file_name=f"调度报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                help="下载包含历史统计和调度建议的CSV文件"
            )
        
        # --- 导出预测图表 ---
        with export_col2:
            # 将Plotly图表转换为PNG图片
            img_bytes = fig.to_image(format="png", width=1200, height=600, scale=2)
            
            st.download_button(
                label="📈 下载预测图表",
                data=img_bytes,
                file_name=f"预测曲线_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png",
                help="下载负荷预测趋势图（PNG格式）"
            )

    except Exception as e:
        st.error(f"发生错误: {e}")
        st.info("请检查上传的 CSV 文件格式是否正确（必须包含 'ds' 和 'y' 两列）。")

else:
    # 初始状态下的提示
    st.info("👈 请在左侧上传数据并点击“开始预测”按钮。")
