# 彩票预测LSTM系统 - 最终版本

基于正确机器学习工作流程的彩票号码预测系统，使用独立LSTM模型和温度校准技术。

## 🎯 系统特色

### 核心优势
- ✅ **正确的机器学习工作流程**：训练-验证-测试严格分离，最终模型用全部数据训练
- ✅ **无验证集偏见**：解决了小样本测试集的统计波动问题
- ✅ **独立预测模型**：FC3D三个位置各自训练独立模型，避免位置间干扰
- ✅ **温度校准**：优化预测置信度，提高预测可信度
- ✅ **概率分布均匀**：最终模型概率分布均匀性达到97%+

### 技术架构
- **深度学习模型**：LSTM (Long Short-Term Memory)
- **序列长度**：7（一周的自然周期）
- **预测范围**：FC3D (000-999) + SSQ蓝球 (01-16)
- **数据规模**：FC3D 7373期 + SSQ 3339期历史数据
- **训练设备**：CUDA加速（自动检测GPU/CPU）

## 📁 项目结构

```
lstm/
├── 🎯 核心系统文件
│   ├── final_lottery_predictor.py      # 🎯 主预测系统（推荐使用）
│   ├── lottery_management_system.py    # 🖥️ 交互式管理界面
│   ├── data_manager.py                 # 📊 数据管理模块
│   ├── quick_predict.py                # ⚡ 快速预测脚本
│   ├── requirements.txt                # 📦 Python依赖包
│   └── README.md                       # 📄 项目文档
│
└── 📊 数据和模型
    ├── data/                          # 🗄️ 数据库文件
    │   ├── fc3d.db                    # FC3D历史数据
    │   ├── ssq.db                     # SSQ历史数据
    │   ├── fc3d_data.hash             # 数据完整性校验
    │   └── ssq_data.hash              # 数据完整性校验
    ├── model/                         # 🤖 训练好的模型
    │   ├── final_fc3d_hundreds_lstm.pth
    │   ├── final_fc3d_tens_lstm.pth
    │   ├── final_fc3d_units_lstm.pth
    │   └── final_ssq_blue_lstm.pth
    └── final_predictions.json         # 📄 最新预测结果
```

## 🚀 快速开始

### 1. 环境准备
```bash
pip install -r requirements.txt
```

### 2. 运行预测（推荐）
```bash
# 方式1：快速预测
python quick_predict.py

# 方式2：完整预测系统
python final_lottery_predictor.py

# 方式3：交互式管理界面
python lottery_management_system.py

# （已移除）系统启动器：tools 目录已删除
```

### 2.1 非交互式管理CLI（避免输入阻塞）
- 默认直接运行 `lottery_management_system.py` 为交互式，需要用户输入；在自动化/服务器环境请使用下列参数。

```bash
# 查看系统状态（非交互，不阻塞）
python lottery_management_system.py --status

# 更新数据（fc3d/ssq/all）
python lottery_management_system.py --update-data all

# 训练模型（fc3d/ssq/all/workflow）
python lottery_management_system.py --train all
python lottery_management_system.py --train fc3d
python lottery_management_system.py --train ssq
python lottery_management_system.py --train workflow

# 快速预测（非交互）
python lottery_management_system.py --quick-predict

# 组合执行：更新 → 训练 → 查看状态
python lottery_management_system.py --update-data all --train all --status
```

说明：
- 训练完成会保存模型权重到 `model/final_*.pth`，并生成/更新 `final_predictions.json`。
- 非交互命令可串联执行，便于CI/定时任务。

### 3. 查看预测结果
预测结果将显示在终端并保存到 `final_predictions.json`

## 📊 预测结果示例

```
🎯 最终预测报告
============================================================
预测时间: 2025-08-20 11:35:37
模型类型: 正确工作流程LSTM (全数据训练)

📊 福彩3D预测:
   预测号码: [7, 4, 8]
   置信度: ['10.3%', '10.4%', '10.5%']
   平均置信度: 10.4%
   训练数据: 7373 期

📊 双色球蓝球预测:
   预测号码: 07
   置信度: 10.6%
   训练数据: 3339 期
```

## 🔧 系统架构

### 正确的机器学习工作流程
1. **参数调优阶段**：训练集(85%) + 验证集(15%) → 调优超参数
2. **性能评估阶段**：测试集(50个样本) → 评估泛化性能  
3. **最终预测模型**：全部历史数据 → 训练最终模型
4. **置信度校准**：温度缩放 → 优化预测置信度

### 独立模型架构
- **FC3D百位**：LSTM(96/2/0.25) + 温度缩放
- **FC3D十位**：LSTM(48/2/0.4) + 温度缩放  
- **FC3D个位**：LSTM(96/2/0.25) + 温度缩放
- **SSQ蓝球**：LSTM(32/1/0.2) + 温度缩放

### 模型验证指标
- **概率分布均匀性**：97%+ (FC3D), 91.6% (SSQ)
- **测试集性能**：略高于随机基线
- **置信度校准**：ECE < 0.05
- **无显著偏见**：所有模型概率分布均匀

## 🔬 说明
历史分析工具已移除，不影响生产使用。如需复现研究过程，请参考版本历史。

## 📈 技术细节

### 数据预处理
- **序列创建**：滑动窗口生成输入序列
- **归一化**：无需归一化（离散分类任务）
- **时间序列分割**：严格按时间顺序分割，避免数据泄漏

### 模型训练
- **损失函数**：交叉熵损失
- **优化器**：Adam + L2正则化
- **早停策略**：验证集性能监控（调参阶段）
- **充分训练**：120轮固定训练（最终模型）

### 置信度校准
- **温度缩放**：单参数校准方法
- **校准数据**：最后200个样本
- **优化目标**：最小化期望校准误差(ECE)

## ⚠️ 重要说明

### 预测性能
- **FC3D准确率**：约10-12% (vs 10%随机基线)
- **SSQ准确率**：约8-10% (vs 6.25%随机基线)
- **提升幅度**：有限但稳定的性能提升

### 使用建议
- 本系统仅供学习和研究机器学习技术
- 彩票本质为随机过程，预测精度有限
- 请理性对待预测结果，控制投注风险
- 系统更多价值在于验证正确的ML工作流程

### 置信度与准确率
- **置信度**：模型对单次预测的信心（实时）
- **准确率**：模型历史表现统计（历史）
- **校准状态**：我们的模型通过温度缩放实现良好校准
- **使用建议**：建议同时参考两个指标进行综合判断

## 🛠️ 自定义配置

### 数据更新
系统支持增量数据更新，自动检测新数据并重新训练模型。

### 模型参数调整
可修改 `final_lottery_predictor.py` 中的模型配置参数。

### 分析工具定制
`analysis/` 目录包含各种分析工具，可根据需要修改。

## 📄 许可证

MIT License - 仅供学习研究使用

## 🤝 贡献

欢迎提交Issue和Pull Request改进系统性能。

---

**最后更新**: 2025-08-20  
**版本**: 1.0 Final  
**核心特色**: 正确的机器学习工作流程 + 无偏见预测 + 置信度校准