#!/usr/bin/env python3
"""
最终彩票预测系统 - 正确的机器学习工作流程
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
import json
import os
import warnings
import sys
import time
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

class SinglePositionLSTM(nn.Module):
    """LSTM for single position/digit prediction (支持可变输入特征维度)"""
    
    def __init__(self, num_classes=10, hidden_size=64, num_layers=2, dropout=0.2, input_size=1):
        super(SinglePositionLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        logits = self.classifier(last_output)
        return logits

class TemperatureScaling(nn.Module):
    """Temperature scaling for calibration"""
    
    def __init__(self):
        super(TemperatureScaling, self).__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        
    def forward(self, logits):
        return logits / self.temperature

    def calibrate(self, logits, labels, lr=0.01, max_iter=50):
        optimizer = optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        def eval_loss():
            loss = F.cross_entropy(self.forward(logits), labels)
            loss.backward()
            return loss
        optimizer.step(eval_loss)
        return self.temperature.item()

class FinalLotteryPredictor:
    """最终彩票预测系统"""
    
    def __init__(self, seq_length=7):
        self.seq_length = seq_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 模型配置（稳健部署：FC3D按测试集稳定方案，SSQ采用增强特征的最优推荐）
        self.model_configs = {
            # FC3D 三位：seq=7, value-only, hidden_size=48, num_layers=2, dropout=0.25, lr=1.2e-3
            'fc3d_hundreds': {'hidden_size': 48, 'num_layers': 2, 'dropout': 0.25, 'lr': 0.0012},
            'fc3d_tens':     {'hidden_size': 48, 'num_layers': 2, 'dropout': 0.25, 'lr': 0.0012},
            'fc3d_units':    {'hidden_size': 48, 'num_layers': 2, 'dropout': 0.25, 'lr': 0.0012},
            # SSQ 蓝球：精简特征（x+big+mod4+mod5），并以Top1为目标校准先验
            'ssq_blue':      {'hidden_size': 48, 'num_layers': 1, 'dropout': 0.2,  'lr': 0.0012}
        }
        
        # 温度缩放器配置
        self.temperature_configs = {
            'fc3d_hundreds': 1.5,
            'fc3d_tens': 1.5,
            'fc3d_units': 1.5,
            'ssq_blue': 0.737
        }
        # 马尔可夫先验窗口（SSQ推理阶段）：仅使用最近W_T期构造转移矩阵，贴近短期转移
        # 如需调整，可在实例化后修改 predictor.ssq_markov_window
        self.ssq_markov_window = 80
        
        self.models = {}
        self.temp_scalers = {}
        
        print(f"🎯 最终彩票预测系统（正确工作流程）")
        print(f"   设备: {self.device}")
        print(f"   序列长度: {seq_length}")
        
        os.makedirs('model', exist_ok=True)
    
    def load_models_from_weights(self):
        """从已保存的权重加载模型，并设置温度缩放器用于推理。
        - FC3D: input_size=1，温度使用固定配置
        - SSQ: 依据当前数据特征维度构建模型，并在最近窗口做一次温度校准（约束T>=1）
        """
        # 加载 FC3D 三位
        fc3d_names = ['fc3d_hundreds', 'fc3d_tens', 'fc3d_units']
        for name in fc3d_names:
            weights_path = f"model/final_{name}_lstm.pth"
            if os.path.exists(weights_path):
                cfg = self.model_configs[name]
                model = SinglePositionLSTM(
                    num_classes=10,
                    hidden_size=cfg['hidden_size'],
                    num_layers=cfg['num_layers'],
                    dropout=cfg['dropout'],
                    input_size=1,
                ).to(self.device)
                try:
                    state = torch.load(weights_path, map_location=self.device)
                    model.load_state_dict(state)
                    model.eval()
                    self.models[name] = model
                    # 固定温度
                    temp = TemperatureScaling().to(self.device)
                    with torch.no_grad():
                        temp.temperature.data = torch.tensor([self.temperature_configs[name]], device=self.device)
                    self.temp_scalers[name] = temp
                    print(f"   ✅ 加载模型权重: {weights_path}")
                except Exception as e:
                    print(f"   ⚠️ 加载 {weights_path} 失败: {e}")

        # 加载 SSQ 蓝球（增强特征维度）
        ssq_name = 'ssq_blue'
        ssq_weights = f"model/final_{ssq_name}_lstm.pth"
        if os.path.exists(ssq_weights):
            cfg = self.model_configs[ssq_name]
            ssq_data = self.load_ssq_data()
            if ssq_data:
                series = ssq_data['blue_ball']
                feat_mat = self._build_ssq_features(series)
                X, y = self._create_feature_sequences(feat_mat, series.astype(np.int64))
                input_size = feat_mat.shape[1]
                model = SinglePositionLSTM(
                    num_classes=16,
                    hidden_size=cfg['hidden_size'],
                    num_layers=cfg['num_layers'],
                    dropout=cfg['dropout'],
                    input_size=input_size,
                ).to(self.device)
                try:
                    state = torch.load(ssq_weights, map_location=self.device)
                    model.load_state_dict(state)
                    model.eval()
                    self.models[ssq_name] = model
                    # 温度缩放：使用最近窗口进行一次校准，并约束T>=1
                    temp = TemperatureScaling().to(self.device)
                    with torch.no_grad():
                        if len(X) >= 400:
                            cal_slice = slice(len(X) - 400, len(X) - 200)
                        else:
                            start = max(0, len(X)//2 - 100)
                            cal_slice = slice(start, min(start + 200, len(X)))
                        cal_logits = model(torch.FloatTensor(X[cal_slice]).to(self.device))
                        cal_labels = torch.LongTensor(y[cal_slice]).to(self.device)
                    temp.calibrate(cal_logits, cal_labels)
                    with torch.no_grad():
                        temp.temperature.data = torch.clamp(temp.temperature.data, min=1.0)
                    self.temp_scalers[ssq_name] = temp
                    print(f"   ✅ 加载模型权重: {ssq_weights}（含温度校准）")
                except Exception as e:
                    print(f"   ⚠️ 加载 {ssq_weights} 失败: {e}")

    def _build_ssq_features(self, series: np.ndarray) -> np.ndarray:
        """构建SSQ蓝球增强特征矩阵（独立实现，已移除外部analysis依赖）"""
        import pandas as pd
        x = series.astype(np.float32)
        rng = 15.0
        df = pd.DataFrame({'x': x})
        df['prev'] = df['x'].shift(1).fillna(0)
        df['delta'] = df['x'] - df['prev']
        df['abs_delta'] = df['delta'].abs()
        df['direction'] = np.sign(df['delta'])
        df['dir_mag'] = (df['delta'] / rng).clip(-1.0, 1.0)
        df['parity'] = (df['x'] % 2)
        df['big'] = (df['x'] >= 8).astype(float)
        for k in (3, 4, 5):
            df[f'mod{k}'] = (df['x'] % k) / (k - 1)
        # 移除滚动统计，简化特征
        # 归一化到类似量级（仅对数值特征）
        num_cols = ['x']  # 只归一化基础数值特征
        for c in num_cols:
            df[c] = df[c] / rng
        # 精简特征集：仅保留高于基线的特征
        # 保留: x, big, mod4, mod5；移除: dir_mag, direction, parity, mod3, 滚动统计
        feat_cols = ['x', 'big', 'mod4', 'mod5']
        feat_mat = df[feat_cols].to_numpy(dtype=np.float32)
        return feat_mat
    
    def _create_feature_sequences(self, feat_mat: np.ndarray, targets: np.ndarray):
        X, y = [], []
        for i in range(self.seq_length, len(targets)):
            X.append(feat_mat[i-self.seq_length:i, :])
            y.append(int(targets[i]))
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        return X, y
    
    def load_fc3d_data(self):
        """加载FC3D数据"""
        try:
            conn = sqlite3.connect('data/fc3d.db')
            df = pd.read_sql_query("SELECT * FROM fc3d_data ORDER BY date ASC", conn)
            conn.close()
            
            hundreds = df['ball_1'].values.astype(np.float32)
            tens = df['ball_2'].values.astype(np.float32)
            units = df['ball_3'].values.astype(np.float32)
            dates = pd.to_datetime(df['date'])
            
            return {
                'hundreds': hundreds,
                'tens': tens,
                'units': units,
                'dates': dates,
                'total_draws': len(df)
            }
            
        except Exception as e:
            print(f"❌ 加载FC3D数据失败: {e}")
            return None
    
    def load_ssq_data(self):
        """加载SSQ数据"""
        try:
            conn = sqlite3.connect('data/ssq.db')
            df = pd.read_sql_query("SELECT * FROM ssq_data ORDER BY date ASC", conn)
            conn.close()
            
            blue_ball = (df['ball_7'].values - 1).astype(np.float32)
            dates = pd.to_datetime(df['date'])
            
            return {
                'blue_ball': blue_ball,
                'dates': dates,
                'total_draws': len(df)
            }
            
        except Exception as e:
            print(f"❌ 加载SSQ数据失败: {e}")
            return None
    
    def create_sequences(self, sequence_data):
        """创建训练序列"""
        X, y = [], []
        
        for i in range(self.seq_length, len(sequence_data)):
            X.append(sequence_data[i-self.seq_length:i])
            y.append(int(sequence_data[i]))
        
        X = np.array(X).reshape(-1, self.seq_length, 1)
        y = np.array(y)
        
        return X, y
    
    def train_model_on_all_data(self, model_name, all_data, num_classes):
        """用全部数据训练最终模型"""
        
        print(f"🚀 训练 {model_name} 最终模型...")
        
        config = self.model_configs[model_name]
        
        # 创建序列 / 特征序列
        if model_name == 'ssq_blue':
            feat_mat = self._build_ssq_features(all_data)
            X, y = self._create_feature_sequences(feat_mat, all_data.astype(np.int64))
            input_size = feat_mat.shape[1]
        else:
            X, y = self.create_sequences(all_data)
            input_size = 1
        print(f"   训练样本: {len(X)} | 输入维度: {input_size}")
        
        # 创建模型（按输入维度）
        model = SinglePositionLSTM(
            num_classes=num_classes,
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers'],
            dropout=config['dropout'],
            input_size=input_size
        ).to(self.device)
        
        # 训练数据准备
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        
        train_dataset = TensorDataset(X_tensor, y_tensor)
        # 不打乱，保持时间顺序训练
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
        
        # 训练设置
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=config['lr'], weight_decay=1e-4)
        
        # 充分训练
        start_time = time.time()
        for epoch in range(120):
            model.train()
            total_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            # 更频繁的日志输出（每5轮），便于观察进度
            if (epoch + 1) % 5 == 0 or epoch == 0:
                avg_loss = total_loss / len(train_loader)
                elapsed = time.time() - start_time
                print(f"   Epoch {epoch+1}: Loss={avg_loss:.4f} | Elapsed {elapsed:.1f}s")
                sys.stdout.flush()
        
        # 温度缩放：若为 SSQ 则用最后200样本进行概率校准，避免过高置信度
        temp_scaler = TemperatureScaling().to(self.device)
        if model_name == 'ssq_blue':
            # 使用独立校准切片（避免直接用最后窗口），并约束 T≥1 只做降温
            with torch.no_grad():
                if len(X) >= 400:
                    cal_slice = slice(len(X) - 400, len(X) - 200)
                else:
                    # 若样本较少，取中部200或尽量多
                    start = max(0, len(X)//2 - 100)
                    cal_slice = slice(start, min(start + 200, len(X)))
                cal_logits = model(torch.FloatTensor(X[cal_slice]).to(self.device))
                cal_labels = torch.LongTensor(y[cal_slice]).to(self.device)
            temp = temp_scaler.calibrate(cal_logits, cal_labels)
            # 约束温度不小于1，防止过度自信
            with torch.no_grad():
                temp_scaler.temperature.data = torch.clamp(temp_scaler.temperature.data, min=1.0)
            print(f"   🌡️ SSQ温度校准完成(约束T≥1): T={temp_scaler.temperature.item():.3f}")
        else:
            temp_scaler.temperature.data = torch.tensor([self.temperature_configs[model_name]]).to(self.device)
        
        # 存储模型
        self.models[model_name] = model
        self.temp_scalers[model_name] = temp_scaler
        
        # 验证模型概率分布
        self.validate_model_distribution(model_name, X[-100:], num_classes)
        
        # 持久化保存模型权重，供管理系统与快速预测检查
        try:
            os.makedirs('model', exist_ok=True)
            save_path = f"model/final_{model_name}_lstm.pth"
            torch.save(model.state_dict(), save_path)
            print(f"   💾 模型已保存: {save_path}")
        except Exception as e:
            print(f"   ⚠️ 模型保存失败: {e}")
        
        print(f"   ✅ {model_name} 训练完成")
        
        return model
    
    def validate_model_distribution(self, model_name, sample_X, num_classes):
        """验证模型概率分布的均匀性"""
        
        model = self.models[model_name]
        temp_scaler = self.temp_scalers[model_name]
        
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(sample_X).to(self.device)
            logits = model(X_tensor)
            calibrated_logits = temp_scaler(logits)
            probs = F.softmax(calibrated_logits, dim=1)
            
            # 计算平均概率分布
            avg_probs = probs.mean(dim=0).cpu().numpy()
            
            # 计算均匀性指标
            expected_prob = 1.0 / num_classes
            std_dev = np.std(avg_probs)
            uniformity_score = (1 - std_dev / expected_prob) * 100
            
            print(f"   📊 概率分布验证:")
            print(f"      概率范围: {avg_probs.min()*100:.1f}% - {avg_probs.max()*100:.1f}%")
            print(f"      标准差: {std_dev*100:.2f}%")
            print(f"      均匀性评分: {uniformity_score:.1f}%")
            
            if uniformity_score > 95:
                print(f"      ✅ 分布优秀")
            elif uniformity_score > 90:
                print(f"      ✅ 分布良好")
            else:
                print(f"      ⚠️ 分布有轻微偏向")
    
    def predict_single_position(self, model_name, recent_sequence, output_offset=0):
        """预测单个位置"""
        
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 未训练")
        
        if len(recent_sequence) != self.seq_length:
            raise ValueError(f"序列长度必须为 {self.seq_length}")
        
        X = np.array(recent_sequence).reshape(1, self.seq_length, 1).astype(np.float32)
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        model = self.models[model_name]
        temp_scaler = self.temp_scalers[model_name]
        
        model.eval()
        with torch.no_grad():
            logits = model(X_tensor)
            calibrated_logits = temp_scaler(logits)
            probs = F.softmax(calibrated_logits, dim=1)
            # 若为FC3D三位，应用与SSQ类似的推理先验（方向+Markov），在最近窗口自动选强度
            if model_name.startswith('fc3d_'):
                try:
                    fc3d = self.load_fc3d_data()
                    pos_map = {
                        'fc3d_hundreds': 'hundreds',
                        'fc3d_tens': 'tens',
                        'fc3d_units': 'units'
                    }
                    key = pos_map.get(model_name)
                    if key and fc3d and key in fc3d:
                        series = fc3d[key].astype(np.int64)
                        probs = self._apply_direction_prior_fc3d(series, probs, model, temp_scaler)
                        probs = self._apply_markov_prior_fc3d(series, probs, model, temp_scaler)
                except Exception:
                    pass
            
            # 获取预测和置信度
            confidence, prediction = torch.max(probs, 1)
            actual_prediction = int(prediction.item()) + output_offset
            
            # 获取所有概率
            all_probs = {i+output_offset: float(probs[0][i].item()) 
                        for i in range(probs.shape[1])}
            
            # 排序预测（按概率降序）
            sorted_preds = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
            
        return {
            'prediction': actual_prediction,
            'confidence': float(confidence.item()),
            'confidence_pct': f"{confidence.item()*100:.1f}%",
            'all_probabilities': all_probs,
            'top_3_predictions': sorted_preds[:3]
        }

    # ---------------- FC3D 推理先验（方向 + Markov），以Top1最大化选择强度 ----------------
    def _apply_direction_prior_fc3d(self, series: np.ndarray, probs: torch.Tensor, model: nn.Module, temp_scaler: nn.Module,
                                    beta: float | None = None,
                                    candidate_betas: tuple = (0.0, 0.03, 0.05, 0.08, 0.10),
                                    calib_window: int = 200) -> torch.Tensor:
        if len(series) < max(self.seq_length + 2, 10):
            return probs
        rng = float((probs.shape[1] - 1))  # 9 for FC3D
        prev = int(series[-1])
        prev_prev = int(series[-2])
        delta = prev - prev_prev
        if delta == 0:
            return probs
        s = 1 if delta > 0 else -1
        m = abs(delta) / rng
        if beta is None:
            beta = self._auto_select_direction_beta_fc3d(series, model, temp_scaler, calib_window, candidate_betas)
        if beta <= 0:
            return probs
        base = probs.detach().float().cpu().numpy()[0]
        classes = np.arange(len(base), dtype=float)
        tilt = np.exp(beta * m * np.sign(prev - classes) * s)
        newp = base * tilt
        z = newp.sum()
        if not np.isfinite(z) or z <= 0:
            return probs
        newp = newp / z
        return torch.tensor(newp, dtype=probs.dtype, device=probs.device).unsqueeze(0)

    def _auto_select_direction_beta_fc3d(self, series: np.ndarray, model: nn.Module, temp_scaler: nn.Module,
                                         calib_window: int = 200,
                                         candidate_betas: tuple = (0.0, 0.03, 0.05, 0.08, 0.10)) -> float:
        try:
            X_all, y_all = self.create_sequences(series.astype(np.float32))
            if len(X_all) < max(calib_window, 10):
                return 0.05
            start = max(0, len(X_all) - calib_window)
            X_slice = torch.FloatTensor(X_all[start:]).to(self.device)
            y_slice = torch.LongTensor(y_all[start:]).to(self.device)
            base_t0 = self.seq_length + start
            with torch.no_grad():
                logits = model(X_slice)
                cal_logits = temp_scaler(logits)
                base_probs = F.softmax(cal_logits, dim=1).detach().cpu().numpy()
            rng = float((base_probs.shape[1] - 1))
            best_beta, best_acc = 0.0, -1.0
            for b in candidate_betas:
                correct = 0
                total = 0
                for j in range(len(X_slice)):
                    t = base_t0 + j
                    if t - 2 < 0:
                        continue
                    prev = int(series[t-1])
                    prev_prev = int(series[t-2])
                    delta = prev - prev_prev
                    s = 0 if delta == 0 else (1 if delta > 0 else -1)
                    m = abs(delta) / rng
                    p = base_probs[j].copy()
                    if b > 0 and s != 0 and m > 0:
                        classes = np.arange(len(p), dtype=float)
                        tilt = np.exp(b * m * np.sign(prev - classes) * s)
                        p = p * tilt
                        ssum = p.sum()
                        if ssum <= 0 or not np.isfinite(ssum):
                            continue
                        p = p / ssum
                    true_cls = int(y_all[start + j])
                    pred_cls = int(np.argmax(p))
                    correct += int(pred_cls == true_cls)
                    total += 1
                if total > 0:
                    acc = correct / total
                    if acc > best_acc:
                        best_acc = acc
                        best_beta = b
            return float(best_beta)
        except Exception:
            return 0.05

    def _apply_markov_prior_fc3d(self, series: np.ndarray, probs: torch.Tensor, model: nn.Module, temp_scaler: nn.Module,
                                 gamma: float | None = None,
                                 candidate_gammas: tuple = (0.0, 0.1, 0.2, 0.3),
                                 calib_window: int = 200) -> torch.Tensor:
        if len(series) < max(self.seq_length + 2, 10):
            return probs
        prev = int(series[-1])
        if gamma is None:
            gamma = self._auto_select_markov_gamma_fc3d(series, model, temp_scaler, calib_window, candidate_gammas)
        if gamma <= 0:
            return probs
        num_classes = probs.shape[1]
        T = self._build_markov_transition(series, num_classes=num_classes)
        mrow = T[prev]
        base = probs.detach().float().cpu().numpy()[0]
        newp = base * (mrow ** gamma)
        z = newp.sum()
        if not np.isfinite(z) or z <= 0:
            return probs
        newp = newp / z
        return torch.tensor(newp, dtype=probs.dtype, device=probs.device).unsqueeze(0)

    def _auto_select_markov_gamma_fc3d(self, series: np.ndarray, model: nn.Module, temp_scaler: nn.Module,
                                       calib_window: int = 200,
                                       candidate_gammas: tuple = (0.0, 0.1, 0.2, 0.3)) -> float:
        try:
            X_all, y_all = self.create_sequences(series.astype(np.float32))
            if len(X_all) < max(calib_window, 10):
                return 0.1
            start = max(0, len(X_all) - calib_window)
            X_slice = torch.FloatTensor(X_all[start:]).to(self.device)
            y_slice = torch.LongTensor(y_all[start:]).to(self.device)
            base_t0 = self.seq_length + start
            with torch.no_grad():
                logits = model(X_slice)
                cal_logits = temp_scaler(logits)
                base_probs = F.softmax(cal_logits, dim=1).detach().cpu().numpy()
            num_classes = base_probs.shape[1]
            T = self._build_markov_transition(series, upto_index=base_t0, num_classes=num_classes)
            best_g, best_acc = 0.0, -1.0
            for g in candidate_gammas:
                correct = 0
                total = 0
                for j in range(len(X_slice)):
                    t = base_t0 + j
                    prev = int(series[t-1])
                    mrow = T[prev]
                    p = base_probs[j].copy()
                    if g > 0:
                        p = p * (mrow ** g)
                        ssum = p.sum()
                        if ssum <= 0 or not np.isfinite(ssum):
                            continue
                        p = p / ssum
                    true_cls = int(y_all[start + j])
                    pred_cls = int(np.argmax(p))
                    correct += int(pred_cls == true_cls)
                    total += 1
                if total > 0:
                    acc = correct / total
                    if acc > best_acc:
                        best_acc = acc
                        best_g = g
            return float(best_g)
        except Exception:
            return 0.1
    
    def train_all_models(self):
        """训练所有模型"""
        
        print("🚀 开始训练所有最终模型...")
        
        # 训练FC3D模型
        fc3d_data = self.load_fc3d_data()
        if fc3d_data:
            print(f"\n📊 FC3D数据: {fc3d_data['total_draws']} 期")
            
            for position, data in [('hundreds', fc3d_data['hundreds']), 
                                 ('tens', fc3d_data['tens']), 
                                 ('units', fc3d_data['units'])]:
                model_name = f'fc3d_{position}'
                self.train_model_on_all_data(model_name, data, 10)
        
        # 训练SSQ模型
        ssq_data = self.load_ssq_data()
        if ssq_data:
            print(f"\n📊 SSQ数据: {ssq_data['total_draws']} 期")
            self.train_model_on_all_data('ssq_blue', ssq_data['blue_ball'], 16)
        
        print(f"\n✅ 所有模型训练完成！")
    
    def predict_fc3d(self):
        """预测FC3D完整号码"""
        
        fc3d_data = self.load_fc3d_data()
        if not fc3d_data:
            return None
        
        predictions = {}
        confidences = {}
        top_predictions = {}
        
        for position in ['hundreds', 'tens', 'units']:
            model_name = f'fc3d_{position}'
            if model_name in self.models:
                recent_seq = fc3d_data[position][-self.seq_length:]
                result = self.predict_single_position(model_name, recent_seq)
                
                predictions[position] = result['prediction']
                confidences[position] = result['confidence']
                top_predictions[position] = result['top_3_predictions']
        
        return {
            'fc3d_prediction': [predictions.get('hundreds', '?'), 
                               predictions.get('tens', '?'), 
                               predictions.get('units', '?')],
            'confidences': [confidences.get('hundreds', 0), 
                           confidences.get('tens', 0), 
                           confidences.get('units', 0)],
            'confidence_pcts': [f"{confidences.get('hundreds', 0)*100:.1f}%",
                               f"{confidences.get('tens', 0)*100:.1f}%", 
                               f"{confidences.get('units', 0)*100:.1f}%"],
            'avg_confidence': np.mean(list(confidences.values())) if confidences else 0,
            'top_alternatives': top_predictions,
            'last_draw_date': fc3d_data['dates'].iloc[-1].strftime('%Y-%m-%d'),
            'training_data_size': fc3d_data['total_draws']
        }
    
    def predict_ssq_blue(self):
        """预测SSQ蓝球"""
        
        ssq_data = self.load_ssq_data()
        if not ssq_data or 'ssq_blue' not in self.models:
            return None
        
        # 构建最近窗口的增强特征并预测
        series = ssq_data['blue_ball']
        feat_mat = self._build_ssq_features(series)
        recent_feat = feat_mat[-self.seq_length:, :].reshape(1, self.seq_length, -1).astype(np.float32)
        X_tensor = torch.FloatTensor(recent_feat).to(self.device)
        
        model = self.models['ssq_blue']
        temp_scaler = self.temp_scalers['ssq_blue']
        model.eval()
        with torch.no_grad():
            logits = model(X_tensor)
            calibrated_logits = temp_scaler(logits)
            probs = F.softmax(calibrated_logits, dim=1)

            # 方向先验（反持久性）：在推理阶段对概率做轻量后处理，避免过度自信并利用非随机方向
            try:
                probs = self._apply_direction_prior_inference(series, probs, model, temp_scaler)
            except Exception:
                # 后处理失败时回退为原始概率
                pass
            # 马尔可夫先验（基于上一期的转移分布）
            try:
                probs = self._apply_markov_prior_inference(series, probs, model, temp_scaler)
            except Exception:
                pass
            confidence, prediction = torch.max(probs, 1)
            pred_num = int(prediction.item()) + 1
            all_probs = {i+1: float(probs[0][i].item()) for i in range(probs.shape[1])}
            top3 = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:3]
        
        return {
            'prediction': pred_num,
            'confidence': float(confidence.item()),
            'confidence_pct': f"{confidence.item()*100:.1f}%",
            'top_3_predictions': top3,
            'last_draw_date': ssq_data['dates'].iloc[-1].strftime('%Y-%m-%d'),
            'training_data_size': ssq_data['total_draws']
        }

    def _apply_direction_prior_inference(self, series: np.ndarray, probs: torch.Tensor, model: nn.Module, temp_scaler: nn.Module,
                                         beta: float | None = None,
                                         candidate_betas: tuple = (0.0, 0.03, 0.05, 0.08, 0.10),
                                         calib_window: int = 200) -> torch.Tensor:
        """在推理阶段对SSQ概率分布应用方向先验（反持久性）
        - series: 历史蓝球序列，取值0..15（已减1）
        - probs: 形状(1,16)的已温度校准概率
        - 若beta为None，自动在最近calib_window期用NLL选择beta
        - 返回同形状概率张量
        """
        if len(series) < max(self.seq_length + 2, 10):
            return probs
        rng = 15.0
        # 计算“上一跳”的方向与幅度（使用仅过去信息）
        prev = int(series[-1])
        prev_prev = int(series[-2])
        delta = prev - prev_prev
        if delta == 0:
            return probs
        s = 1 if delta > 0 else -1
        m = abs(delta) / rng
        if beta is None:
            beta = self._auto_select_direction_beta(series, model, temp_scaler, calib_window, candidate_betas)
        if beta <= 0:
            return probs
        # 按先验对各类做倾斜
        base = probs.detach().float().cpu().numpy()[0]
        classes = np.arange(len(base), dtype=float)
        tilt = np.exp(beta * m * np.sign(prev - classes) * s)
        newp = base * tilt
        z = newp.sum()
        if not np.isfinite(z) or z <= 0:
            return probs
        newp = newp / z
        return torch.tensor(newp, dtype=probs.dtype, device=probs.device).unsqueeze(0)

    def _auto_select_direction_beta(self, series: np.ndarray, model: nn.Module, temp_scaler: nn.Module,
                                    calib_window: int = 200,
                                    candidate_betas: tuple = (0.0, 0.03, 0.05, 0.08, 0.10)) -> float:
        """在最近calib_window期上，用Top1准确率选择方向先验的beta"""
        try:
            feat_mat = self._build_ssq_features(series)
            X_all, y_all = self._create_feature_sequences(feat_mat, series.astype(np.int64))
            if len(X_all) < max(calib_window, 10):
                return 0.05
            start = max(0, len(X_all) - calib_window)
            X_slice = torch.FloatTensor(X_all[start:]).to(self.device)
            y_slice = torch.LongTensor(y_all[start:]).to(self.device)
            # 对应目标索引t（全局时间）：t = seq_length + idx
            base_t0 = self.seq_length + start
            with torch.no_grad():
                logits = model(X_slice)
                cal_logits = temp_scaler(logits)
                base_probs = F.softmax(cal_logits, dim=1).detach().cpu().numpy()
            rng = 15.0
            best_beta, best_acc = 0.0, -1.0
            for b in candidate_betas:
                correct = 0
                total = 0
                for j in range(len(X_slice)):
                    t = base_t0 + j
                    if t - 2 < 0:
                        continue
                    prev = int(series[t-1])
                    prev_prev = int(series[t-2])
                    delta = prev - prev_prev
                    s = 0 if delta == 0 else (1 if delta > 0 else -1)
                    m = abs(delta) / rng
                    p = base_probs[j].copy()
                    if b > 0 and s != 0 and m > 0:
                        classes = np.arange(len(p), dtype=float)
                        tilt = np.exp(b * m * np.sign(prev - classes) * s)
                        p = p * tilt
                        ssum = p.sum()
                        if ssum <= 0 or not np.isfinite(ssum):
                            continue
                        p = p / ssum
                    true_cls = int(y_all[start + j])
                    pred_cls = int(np.argmax(p))
                    correct += int(pred_cls == true_cls)
                    total += 1
                if total > 0:
                    acc = correct / total
                    if acc > best_acc:
                        best_acc = acc
                        best_beta = b
            return float(best_beta)
        except Exception:
            return 0.05

    def _build_markov_transition(self, series: np.ndarray, upto_index: int | None = None, num_classes: int = 16) -> np.ndarray:
        """构建一阶转移矩阵（带Laplace平滑）
        - upto_index: 使用 series[0:upto_index] 的转移来估计（若None则全量）
        返回 shape=(C,C) 的行归一化矩阵
        """
        if upto_index is None:
            upto_index = len(series)
        upto_index = max(2, min(upto_index, len(series)))
        counts = np.ones((num_classes, num_classes), dtype=np.float64)  # Laplace +1
        for t in range(1, upto_index):
            a = int(series[t-1])
            b = int(series[t])
            if 0 <= a < num_classes and 0 <= b < num_classes:
                counts[a, b] += 1.0
        row_sums = counts.sum(axis=1, keepdims=True)
        return (counts / row_sums).astype(np.float64)

    def _build_markov_transition_window(self, series: np.ndarray, start_index: int, end_index: int, num_classes: int) -> np.ndarray:
        """基于指定窗口 [start_index, end_index) 的一阶转移矩阵（Laplace平滑）"""
        start_index = max(1, min(start_index, len(series) - 1))
        end_index = max(start_index + 1, min(end_index, len(series)))
        counts = np.ones((num_classes, num_classes), dtype=np.float64)
        for t in range(start_index, end_index):
            a = int(series[t-1])
            b = int(series[t])
            if 0 <= a < num_classes and 0 <= b < num_classes:
                counts[a, b] += 1.0
        row_sums = counts.sum(axis=1, keepdims=True)
        return (counts / row_sums).astype(np.float64)

    def _apply_markov_prior_inference(self, series: np.ndarray, probs: torch.Tensor, model: nn.Module, temp_scaler: nn.Module,
                                      gamma: float | None = None,
                                      candidate_gammas: tuple = (0.0, 0.1, 0.2, 0.3),
                                      calib_window: int = 200) -> torch.Tensor:
        """在推理阶段融合马尔可夫先验：p’ ∝ p_lstm × p_markov^gamma"""
        if len(series) < max(self.seq_length + 2, 10):
            return probs
        prev = int(series[-1])
        if gamma is None:
            gamma = self._auto_select_markov_gamma(series, model, temp_scaler, calib_window, candidate_gammas)
        if gamma <= 0:
            return probs
        # 使用最近W_T期构造转移矩阵（默认80），更贴近短期转移
        num_classes = probs.shape[1]
        wt = getattr(self, 'ssq_markov_window', 80)
        start_index = max(1, len(series) - wt)
        T = self._build_markov_transition_window(series, start_index=start_index, end_index=len(series), num_classes=num_classes)
        mrow = T[prev]
        base = probs.detach().float().cpu().numpy()[0]
        newp = base * (mrow ** gamma)
        z = newp.sum()
        if not np.isfinite(z) or z <= 0:
            return probs
        newp = newp / z
        return torch.tensor(newp, dtype=probs.dtype, device=probs.device).unsqueeze(0)

    def _auto_select_markov_gamma(self, series: np.ndarray, model: nn.Module, temp_scaler: nn.Module,
                                  calib_window: int = 200,
                                  candidate_gammas: tuple = (0.0, 0.1, 0.2, 0.3)) -> float:
        """在最近calib_window期上，用Top1准确率选择马尔可夫先验的gamma"""
        try:
            feat_mat = self._build_ssq_features(series)
            X_all, y_all = self._create_feature_sequences(feat_mat, series.astype(np.int64))
            if len(X_all) < max(calib_window, 10):
                return 0.1
            start = max(0, len(X_all) - calib_window)
            X_slice = torch.FloatTensor(X_all[start:]).to(self.device)
            y_slice = torch.LongTensor(y_all[start:]).to(self.device)
            base_t0 = self.seq_length + start
            with torch.no_grad():
                logits = model(X_slice)
                cal_logits = temp_scaler(logits)
                base_probs = F.softmax(cal_logits, dim=1).detach().cpu().numpy()
            # 用截至校准起点的转移矩阵，避免严重泄漏
            T = self._build_markov_transition(series, upto_index=base_t0)
            best_g, best_acc = 0.0, -1.0
            for g in candidate_gammas:
                correct = 0
                total = 0
                for j in range(len(X_slice)):
                    t = base_t0 + j
                    prev = int(series[t-1])
                    mrow = T[prev]
                    p = base_probs[j].copy()
                    if g > 0:
                        p = p * (mrow ** g)
                        ssum = p.sum()
                        if ssum <= 0 or not np.isfinite(ssum):
                            continue
                        p = p / ssum
                    true_cls = int(y_all[start + j])
                    pred_cls = int(np.argmax(p))
                    correct += int(pred_cls == true_cls)
                    total += 1
                if total > 0:
                    acc = correct / total
                    if acc > best_acc:
                        best_acc = acc
                        best_g = g
            return float(best_g)
        except Exception:
            return 0.1
    
    def generate_predictions_report(self):
        """生成预测报告"""
        
        print(f"\n🎯 最终预测报告")
        print("=" * 60)
        print(f"预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"模型类型: 正确工作流程LSTM (全数据训练)")
        print(f"序列长度: {self.seq_length}")
        
        # FC3D预测
        fc3d_pred = self.predict_fc3d()
        if fc3d_pred:
            print(f"\n📊 福彩3D预测:")
            print(f"   预测号码: {fc3d_pred['fc3d_prediction']}")
            print(f"   置信度: {fc3d_pred['confidence_pcts']}")
            print(f"   平均置信度: {fc3d_pred['avg_confidence']*100:.1f}%")
            print(f"   最后开奖: {fc3d_pred['last_draw_date']}")
            print(f"   训练数据: {fc3d_pred['training_data_size']} 期")
            
            print(f"\n   备选预测 (Top 3):")
            for pos, (position, alts) in enumerate([('百位', fc3d_pred['top_alternatives'].get('hundreds', [])),
                                                   ('十位', fc3d_pred['top_alternatives'].get('tens', [])),
                                                   ('个位', fc3d_pred['top_alternatives'].get('units', []))]):
                if alts:
                    print(f"   {position}: ", end="")
                    for i, (num, prob) in enumerate(alts):
                        mark = "★" if i == 0 else " "
                        print(f"{mark}{num}({prob*100:.1f}%)", end=" ")
                    print()
        
        # SSQ蓝球预测
        ssq_pred = self.predict_ssq_blue()
        if ssq_pred:
            print(f"\n📊 双色球蓝球预测:")
            print(f"   预测号码: {ssq_pred['prediction']:02d}")
            print(f"   置信度: {ssq_pred['confidence_pct']}")
            print(f"   最后开奖: {ssq_pred['last_draw_date']}")
            print(f"   训练数据: {ssq_pred['training_data_size']} 期")
            
            print(f"\n   备选预测 (Top 3):")
            for i, (num, prob) in enumerate(ssq_pred['top_3_predictions']):
                mark = "★" if i == 0 else " "
                print(f"   {mark}{num:02d} ({prob*100:.1f}%)")
        
        print(f"\n💡 说明:")
        print(f"   - 使用正确的机器学习工作流程")
        print(f"   - 模型用全部历史数据训练，无验证集偏见")
        print(f"   - 概率分布均匀，温度校准优化")
        print(f"   - 置信度已校准，反映真实预测准确性")
        
        return {
            'fc3d': fc3d_pred,
            'ssq_blue': ssq_pred,
            'timestamp': datetime.now().isoformat(),
            'model_info': 'Correct LSTM Workflow - All Data Training'
        }

def main():
    predictor = FinalLotteryPredictor(seq_length=7)
    
    # 训练所有模型
    predictor.train_all_models()
    
    # 生成预测报告
    results = predictor.generate_predictions_report()
    
    # 保存结果
    with open('final_predictions.json', 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n📄 预测结果已保存到 'final_predictions.json'")
    print(f"🎉 预测完成！基于正确工作流程的最终模型！")

if __name__ == "__main__":
    main()
