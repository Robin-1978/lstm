#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一数据管理器 - 简化彩票数据获取和处理逻辑
支持双色球和福彩3D的增量获取和LSTM训练数据准备
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import sqlite3
import os
from datetime import datetime, timedelta
import logging
from typing import List, Tuple, Optional, Dict
import time
import random

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LotteryDataManager:
    """统一的彩票数据管理器"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.ensure_data_dir()
        
        # 数据库配置
        self.db_configs = {
            'ssq': {
                'db_path': os.path.join(data_dir, 'ssq.db'),
                'url_template': 'https://caipiao.eastmoney.com/pub/Result/History/ssq?page={}',
                'table_name': 'ssq_data',
                'ball_count': 7,  # 6红球 + 1蓝球
                'ball_ranges': [(1, 33)] * 6 + [(1, 16)],  # 红球1-33，蓝球1-16
            },
            'fc3d': {
                'db_path': os.path.join(data_dir, 'fc3d.db'),
                'url_template': 'https://caipiao.eastmoney.com/pub/Result/History/fc3d?page={}',
                'table_name': 'fc3d_data',
                'ball_count': 3,  # 3个球
                'ball_ranges': [(0, 9)] * 3,  # 每个球0-9
            }
        }
    
    def ensure_data_dir(self):
        """确保数据目录存在"""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            logger.info(f"创建数据目录: {self.data_dir}")
    
    def create_tables(self, lottery_type: str):
        """创建数据表"""
        config = self.db_configs[lottery_type]
        conn = sqlite3.connect(config['db_path'])
        
        if lottery_type == 'ssq':
            # 双色球表
            conn.execute('''
                CREATE TABLE IF NOT EXISTS ssq_data (
                    id TEXT PRIMARY KEY,
                    date TEXT NOT NULL,
                    week TEXT,
                    ball_1 INTEGER,
                    ball_2 INTEGER,
                    ball_3 INTEGER,
                    ball_4 INTEGER,
                    ball_5 INTEGER,
                    ball_6 INTEGER,
                    ball_7 INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
        else:  # fc3d
            # 福彩3D表
            conn.execute('''
                CREATE TABLE IF NOT EXISTS fc3d_data (
                    id TEXT PRIMARY KEY,
                    date TEXT NOT NULL,
                    week TEXT,
                    ball_1 INTEGER,
                    ball_2 INTEGER,
                    ball_3 INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
        
        conn.commit()
        conn.close()
    
    def clean_text(self, text: str) -> str:
        """清理文本数据"""
        return text.replace("\n", "").replace("\r", "").strip()
    
    def fetch_page_data(self, lottery_type: str, page: int) -> Tuple[Optional[List], Optional[List]]:
        """获取指定页面的数据"""
        config = self.db_configs[lottery_type]
        url = config['url_template'].format(page)
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            logger.warning(f"获取页面{page}失败: {e}")
            return None, None
        
        soup = BeautifulSoup(response.text, "html.parser")
        table = soup.find("table")
        if table is None:
            logger.warning(f"页面{page}未找到数据表")
            return None, None
        
        headers = [self.clean_text(header.text) for header in table.find_all("th")]
        rows = []
        
        for row in table.find_all("tr")[1:]:  # 跳过表头
            cols = row.find_all("td")
            cols = [self.clean_text(col.text) for col in cols]
            if any(cols):
                rows.append(cols)
        
        return headers, rows
    
    def parse_lottery_data(self, lottery_type: str, row_data: List[str]) -> Optional[Dict]:
        """解析彩票数据行"""
        try:
            # 提取日期和星期
            date_match = row_data[1]  # 假设格式: "2024-01-15(星期一)"
            import re
            date_week = re.search(r"(\d{4}-\d{2}-\d{2})\((星期\w+)\)", date_match)
            if not date_week:
                logger.warning(f"无法解析日期: {date_match}")
                return None
            
            date_str, week_str = date_week.groups()
            
            # 解析号码
            numbers_str = row_data[3]  # 第4列包含号码
            
            if lottery_type == 'ssq':
                # 双色球: 每2个字符一个号码，共7个号码
                numbers = [numbers_str[i:i+2] for i in range(0, len(numbers_str), 2)]
                if len(numbers) != 7:
                    logger.warning(f"双色球号码数量不正确: {numbers}")
                    return None
            else:  # fc3d
                # 福彩3D: 每1个字符一个号码，共3个号码
                numbers = [numbers_str[i:i+1] for i in range(0, len(numbers_str), 1)]
                if len(numbers) != 3:
                    logger.warning(f"福彩3D号码数量不正确: {numbers}")
                    return None
            
            # 构建数据字典
            data = {
                'id': row_data[0],
                'date': date_str,
                'week': week_str,
            }
            
            # 添加球号
            for i, num in enumerate(numbers, 1):
                data[f'ball_{i}'] = int(num)
            
            return data
            
        except Exception as e:
            logger.error(f"解析数据失败: {e}, 原始数据: {row_data}")
            return None
    
    def get_latest_id(self, lottery_type: str) -> Optional[str]:
        """获取数据库中最新的ID"""
        config = self.db_configs[lottery_type]
        conn = sqlite3.connect(config['db_path'])
        
        cursor = conn.execute(f"SELECT id FROM {config['table_name']} ORDER BY date DESC LIMIT 1")
        result = cursor.fetchone()
        conn.close()
        
        return result[0] if result else None
    
    def save_data(self, lottery_type: str, data_list: List[Dict]) -> int:
        """保存数据到数据库"""
        if not data_list:
            return 0
        
        config = self.db_configs[lottery_type]
        conn = sqlite3.connect(config['db_path'])
        saved_count = 0
        
        try:
            for data in data_list:
                # 检查是否已存在
                cursor = conn.execute(
                    f"SELECT COUNT(*) FROM {config['table_name']} WHERE id = ?",
                    (data['id'],)
                )
                if cursor.fetchone()[0] > 0:
                    continue  # 已存在，跳过
                
                # 构建插入SQL
                if lottery_type == 'ssq':
                    sql = f"""
                        INSERT INTO {config['table_name']} 
                        (id, date, week, ball_1, ball_2, ball_3, ball_4, ball_5, ball_6, ball_7)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """
                    values = (
                        data['id'], data['date'], data['week'],
                        data['ball_1'], data['ball_2'], data['ball_3'], data['ball_4'],
                        data['ball_5'], data['ball_6'], data['ball_7']
                    )
                else:  # fc3d
                    sql = f"""
                        INSERT INTO {config['table_name']} 
                        (id, date, week, ball_1, ball_2, ball_3)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """
                    values = (
                        data['id'], data['date'], data['week'],
                        data['ball_1'], data['ball_2'], data['ball_3']
                    )
                
                conn.execute(sql, values)
                saved_count += 1
                logger.info(f"保存数据: {data['id']} - {data['date']}")
            
            conn.commit()
            
        except Exception as e:
            logger.error(f"保存数据失败: {e}")
            conn.rollback()
        finally:
            conn.close()
        
        return saved_count
    
    def incremental_update(self, lottery_type: str, max_pages: int = 10) -> int:
        """增量更新数据"""
        logger.info(f"开始增量更新{lottery_type}数据...")
        
        # 确保表存在
        self.create_tables(lottery_type)
        
        # 获取最新ID
        latest_id = self.get_latest_id(lottery_type)
        logger.info(f"数据库最新ID: {latest_id}")
        
        total_saved = 0
        page = 1
        found_existing = False
        
        while page <= max_pages and not found_existing:
            logger.info(f"抓取第{page}页数据...")
            
            headers, rows = self.fetch_page_data(lottery_type, page)
            if not headers or not rows:
                logger.warning(f"第{page}页无数据，停止更新")
                break
            
            new_data = []
            for row in rows:
                parsed_data = self.parse_lottery_data(lottery_type, row)
                if parsed_data:
                    if latest_id and parsed_data['id'] == latest_id:
                        logger.info(f"遇到已存在数据: {parsed_data['id']}，停止更新")
                        found_existing = True
                        break
                    new_data.append(parsed_data)
            
            if new_data:
                saved = self.save_data(lottery_type, new_data)
                total_saved += saved
                logger.info(f"第{page}页保存了{saved}条新数据")
            
            page += 1
            time.sleep(1)  # 避免请求过快
        
        logger.info(f"{lottery_type}增量更新完成，共保存{total_saved}条新数据")
        return total_saved
    
    def load_data(self, lottery_type: str, limit: Optional[int] = None) -> pd.DataFrame:
        """加载数据"""
        config = self.db_configs[lottery_type]
        conn = sqlite3.connect(config['db_path'])
        
        sql = f"SELECT * FROM {config['table_name']} ORDER BY date ASC"
        if limit:
            sql += f" LIMIT {limit}"
        
        df = pd.read_sql_query(sql, conn)
        conn.close()
        
        return df
    
    def prepare_lstm_data(self, lottery_type: str, target_ball: int = 1, seq_length: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """为LSTM准备训练数据"""
        df = self.load_data(lottery_type)
        
        if df.empty:
            raise ValueError(f"没有{lottery_type}数据")
        
        # 提取目标球的数据序列
        target_column = f'ball_{target_ball}'
        if target_column not in df.columns:
            raise ValueError(f"目标球{target_ball}不存在")
        
        sequence = df[target_column].values
        
        # 根据彩票类型调整数据范围
        if lottery_type == 'ssq':
            if target_ball <= 6:  # 红球
                sequence = sequence - 1  # 转换为0-32
            else:  # 蓝球
                sequence = sequence - 1  # 转换为0-15
        else:  # fc3d (0-9不需要调整)
            pass
        
        # 创建序列数据
        X, y = [], []
        for i in range(len(sequence) - seq_length):
            X.append(sequence[i:i + seq_length])
            y.append(sequence[i + seq_length])
        
        return np.array(X), np.array(y)
    
    def get_data_stats(self, lottery_type: str) -> Dict:
        """获取数据统计信息"""
        df = self.load_data(lottery_type)
        
        if df.empty:
            return {'total_records': 0}
        
        config = self.db_configs[lottery_type]
        stats = {
            'total_records': len(df),
            'date_range': (df['date'].min(), df['date'].max()),
            'ball_stats': {}
        }
        
        # 统计各球号分布
        for i in range(1, config['ball_count'] + 1):
            ball_col = f'ball_{i}'
            if ball_col in df.columns:
                ball_data = df[ball_col]
                stats['ball_stats'][f'ball_{i}'] = {
                    'min': int(ball_data.min()),
                    'max': int(ball_data.max()),
                    'mean': float(ball_data.mean()),
                    'std': float(ball_data.std()),
                    'most_common': int(ball_data.mode().iloc[0]) if not ball_data.mode().empty else None
                }
        
        return stats


def main():
    """测试数据管理器"""
    print("=== 彩票数据管理器测试 ===")
    
    manager = LotteryDataManager()
    
    # 测试双色球数据
    print("\n1. 测试双色球数据增量更新...")
    saved_ssq = manager.incremental_update('ssq', max_pages=3)
    print(f"双色球保存了{saved_ssq}条新数据")
    
    # 获取双色球统计
    print("\n2. 双色球数据统计:")
    ssq_stats = manager.get_data_stats('ssq')
    print(f"总记录数: {ssq_stats['total_records']}")
    if ssq_stats['total_records'] > 0:
        print(f"日期范围: {ssq_stats['date_range']}")
        print("各球统计:")
        for ball_name, stats in ssq_stats['ball_stats'].items():
            print(f"  {ball_name}: 范围{stats['min']}-{stats['max']}, 平均{stats['mean']:.1f}, 最常见{stats['most_common']}")
    
    # 测试福彩3D数据
    print("\n3. 测试福彩3D数据增量更新...")
    saved_3d = manager.incremental_update('fc3d', max_pages=3)
    print(f"福彩3D保存了{saved_3d}条新数据")
    
    # 获取福彩3D统计
    print("\n4. 福彩3D数据统计:")
    fc3d_stats = manager.get_data_stats('fc3d')
    print(f"总记录数: {fc3d_stats['total_records']}")
    if fc3d_stats['total_records'] > 0:
        print(f"日期范围: {fc3d_stats['date_range']}")
        print("各球统计:")
        for ball_name, stats in fc3d_stats['ball_stats'].items():
            print(f"  {ball_name}: 范围{stats['min']}-{stats['max']}, 平均{stats['mean']:.1f}, 最常见{stats['most_common']}")
    
    # 测试LSTM数据准备
    if ssq_stats['total_records'] > 50:
        print("\n5. 准备双色球蓝球LSTM数据...")
        try:
            X, y = manager.prepare_lstm_data('ssq', target_ball=7, seq_length=20)
            print(f"LSTM数据形状: X={X.shape}, y={y.shape}")
            print(f"数据范围: X={X.min()}-{X.max()}, y={y.min()}-{y.max()}")
            print(f"前5个序列: {X[:5]}")
            print(f"前5个目标: {y[:5]}")
        except Exception as e:
            print(f"LSTM数据准备失败: {e}")
    
    if fc3d_stats['total_records'] > 50:
        print("\n6. 准备福彩3D第1球LSTM数据...")
        try:
            X, y = manager.prepare_lstm_data('fc3d', target_ball=1, seq_length=15)
            print(f"LSTM数据形状: X={X.shape}, y={y.shape}")
            print(f"数据范围: X={X.min()}-{X.max()}, y={y.min()}-{y.max()}")
        except Exception as e:
            print(f"LSTM数据准备失败: {e}")
    
    print("\n=== 测试完成 ===")


if __name__ == "__main__":
    main()
