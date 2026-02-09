# 配电网负荷预测与优化调度软件

基于 Prophet 时间序列算法的电力负荷预测系统，支持历史数据分析、短期负荷预测和优化调度方案生成。

## 功能特点

- 📊 **历史负荷数据分析**：自动计算最大、最小、平均负荷
- 🔮 **短期负荷预测**：使用 Facebook Prophet 算法预测未来 7 天小时级负荷
- ⚡ **优化调度方案**：峰值削减策略，自动检测超限时间点并生成调度建议
- 📈 **可视化展示**：Plotly 交互式图表，支持缩放和数据查看
- 📥 **报告导出**：一键导出 CSV 报告和预测图表

## 快速开始

### 1. 安装依赖

```bash
pip install pandas prophet plotly streamlit kaleido
```

### 2. 运行应用

**方式一：双击运行（推荐）**
- 直接双击 `start_app.bat`
- 在浏览器打开 http://localhost:8501

**方式二：命令行运行**
```bash
streamlit run app.py
```

## 文件结构

```
├── app.py          # Streamlit 网页应用主程序
├── main.py         # 命令行版本（备用）
├── data.csv        # 示例负荷数据
├── start_app.bat   # Windows 一键启动脚本
└── README.md       # 项目说明
```

## 数据格式

CSV 文件需包含以下两列：
- `ds`：时间戳（如 `2023-01-01 00:00:00`）
- `y`：负荷值（如 `450.5`）

## 技术栈

- Python 3.8+
- Prophet（时间序列预测）
- Streamlit（Web 界面）
- Plotly（可视化）
- Pandas（数据处理）

## 许可证

MIT License
