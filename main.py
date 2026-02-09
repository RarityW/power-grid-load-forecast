# main.py
# 导入需要的库
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly
import plotly.graph_objs as go

# --- 功能模块定义 ---

def load_data(file_path):
    """
    功能：加载数据
    输入：文件路径
    输出：处理好的DataFrame
    """
    print(f"正在加载数据: {file_path}...")
    df = pd.read_csv(file_path, parse_dates=['ds'])
    print("数据加载成功！前5行数据：")
    print(df.head())
    print("-" * 30)
    return df

def analyze_history(df):
    """
    功能：历史负荷数据分析
    输入：数据DataFrame
    """
    print("正在进行历史负荷分析...")
    max_load = df['y'].max()
    min_load = df['y'].min()
    avg_load = df['y'].mean()
    
    print(f"历史最高负荷: {max_load:.2f} MW")
    print(f"历史最低负荷: {min_load:.2f} MW")
    print(f"历史平均负荷: {avg_load:.2f} MW")
    print("-" * 30)
    return max_load, min_load, avg_load

def predict_load(df, days=7):
    """
    功能：短期负荷预测
    输入：历史数据，预测天数
    输出：模型对象，预测结果DataFrame
    """
    print(f"开始训练模型并预测未来 {days} 天...")
    model = Prophet()
    model.fit(df)
    
    future = model.make_future_dataframe(periods=24*days, freq='H')
    forecast = model.predict(future)
    
    print("预测完成！")
    print("-" * 30)
    return model, forecast

def generate_schedule(forecast, threshold):
    """
    功能：生成调度方案（峰值削减）
    输入：预测结果，负荷阈值
    输出：调度建议DataFrame
    """
    print(f"正在生成优化调度方案 (阈值: {threshold} MW)...")
    
    # 筛选出未来预测中超过阈值的时间点
    # 注意：我们只看未来的预测部分，所以简单起见取最后7天
    future_forecast = forecast.tail(24*7).copy()
    
    # 找出超限的时刻
    overload_mask = future_forecast['yhat'] > threshold
    overload_points = future_forecast[overload_mask]
    
    if not overload_points.empty:
        print("警告：检测到未来通过以下时间点负荷将超过阈值，建议进行削峰调度：")
        for index, row in overload_points.iterrows():
            excess = row['yhat'] - threshold
            print(f"时间: {row['ds']}, 预测负荷: {row['yhat']:.2f}, 建议削减: {excess:.2f} MW")
    else:
        print("系统安全：未来7天预测负荷均未超过阈值，无需特殊调度。")
    
    print("-" * 30)
    return future_forecast

def visualize(model, forecast, threshold):
    """
    功能：可视化展示
    """
    print("正在生成可视化图表...")
    fig = plot_plotly(model, forecast)
    
    # 添加一条红色的阈值线
    fig.add_shape(
        type="line",
        x0=forecast['ds'].min(),
        y0=threshold,
        x1=forecast['ds'].max(),
        y1=threshold,
        line=dict(color="Red", width=2, dash="dashdot"),
    )
    
    fig.update_layout(
        title_text='配电网负荷预测与优化调度分析',
        xaxis_title="时间",
        yaxis_title="负荷 (MW)",
        showlegend=True
    )
    
    fig.show()
    print("图表已生成。")

# --- 主程序入口 ---

if __name__ == "__main__":
    # 1. 加载数据
    data = load_data('data.csv')
    
    # 2. 历史分析
    analyze_history(data)
    
    # 3. 预测未来
    model, forecast = predict_load(data, days=7)
    
    # 4. 优化调度
    # 假设我们设定阈值为 400 MW (根据数据情况调整，示例数据跑出来大概在400左右)
    # 为了演示效果，我们设一个稍微低一点的阈值，比如 420
    # 注意：之前的示例数据跑出来大概也是几百，具体看forecast结果
    # 我们先设一个动态阈值：历史均值 * 2.5，或者直接指定
    THRESHOLD = 400 
    generate_schedule(forecast, threshold=THRESHOLD)
    
    # 5. 可视化
    visualize(model, forecast, threshold=THRESHOLD)
