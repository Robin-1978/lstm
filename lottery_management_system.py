#!/usr/bin/env python3
"""
彩票预测管理系统 - 完整交互式界面
提供更新数据、训练模型、预测结果等完整功能
"""

import os
import sys
import json
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
import subprocess
import time
import argparse

class LotteryManagementSystem:
    """彩票预测管理系统"""
    
    def __init__(self):
        self.system_name = "🎯 彩票预测LSTM管理系统"
        self.version = "v1.0 Final"
        
    def display_header(self):
        """显示系统头部信息"""
        print("\n" + "=" * 70)
        print(f"{self.system_name}")
        print(f"版本: {self.version}")
        print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
    
    def display_main_menu(self):
        """显示主菜单"""
        print("\n📋 主菜单:")
        print("   1️⃣  数据管理")
        print("   2️⃣  模型训练")
        print("   3️⃣  预测分析")
        print("   4️⃣  系统状态")
        print("   0️⃣  退出系统")
        print("-" * 50)
    
    def display_data_menu(self):
        """显示数据管理菜单"""
        print("\n📊 数据管理:")
        print("   1. 查看数据状态")
        print("   2. 更新全部数据")
        print("   0. 返回主菜单")
    
    def display_training_menu(self):
        """显示模型训练菜单"""
        print("\n🤖 模型训练:")
        print("   1. 查看模型状态")
        print("   2. 训练全部模型")
        print("   3. 训练FC3D模型")
        print("   4. 训练SSQ模型")
        print("   0. 返回主菜单")
    
    def display_prediction_menu(self):
        """显示预测分析菜单"""
        print("\n🎯 预测分析:")
        print("   1. 快速预测（不训练）")
        print("   2. 生成详细预测报告（将重新训练）")
        print("   0. 返回主菜单")
    
    def check_data_status(self):
        """检查数据状态"""
        print("\n📊 数据状态检查...")
        
        # FC3D数据检查
        try:
            conn = sqlite3.connect('data/fc3d.db')
            df_fc3d = pd.read_sql_query("SELECT COUNT(*) as count, MAX(date) as last_date FROM fc3d_data", conn)
            conn.close()
            
            fc3d_count = df_fc3d['count'].iloc[0]
            fc3d_last = df_fc3d['last_date'].iloc[0]
            
            print(f"   ✅ FC3D数据: {fc3d_count} 期")
            print(f"      最新日期: {fc3d_last}")
            
            # 检查数据新鲜度
            last_date = pd.to_datetime(fc3d_last)
            days_old = (datetime.now() - last_date).days
            
            if days_old > 7:
                print(f"      ⚠️ 数据较旧: {days_old} 天前")
            elif days_old > 3:
                print(f"      📅 数据一般: {days_old} 天前")
            else:
                print(f"      ✅ 数据新鲜: {days_old} 天前")
                
        except Exception as e:
            print(f"   ❌ FC3D数据检查失败: {e}")
        
        # SSQ数据检查
        try:
            conn = sqlite3.connect('data/ssq.db')
            df_ssq = pd.read_sql_query("SELECT COUNT(*) as count, MAX(date) as last_date FROM ssq_data", conn)
            conn.close()
            
            ssq_count = df_ssq['count'].iloc[0]
            ssq_last = df_ssq['last_date'].iloc[0]
            
            print(f"   ✅ SSQ数据: {ssq_count} 期")
            print(f"      最新日期: {ssq_last}")
            
            # 检查数据新鲜度
            last_date = pd.to_datetime(ssq_last)
            days_old = (datetime.now() - last_date).days
            
            if days_old > 7:
                print(f"      ⚠️ 数据较旧: {days_old} 天前")
            elif days_old > 3:
                print(f"      📅 数据一般: {days_old} 天前")
            else:
                print(f"      ✅ 数据新鲜: {days_old} 天前")
                
        except Exception as e:
            print(f"   ❌ SSQ数据检查失败: {e}")
    
    def check_model_status(self):
        """检查模型状态"""
        print("\n🤖 模型状态检查...")
        
        model_files = [
            ('FC3D百位', 'model/final_fc3d_hundreds_lstm.pth'),
            ('FC3D十位', 'model/final_fc3d_tens_lstm.pth'),
            ('FC3D个位', 'model/final_fc3d_units_lstm.pth'),
            ('SSQ蓝球', 'model/final_ssq_blue_lstm.pth')
        ]
        
        all_exist = True
        for name, path in model_files:
            if os.path.exists(path):
                # 获取文件信息
                stat = os.stat(path)
                size_mb = stat.st_size / (1024 * 1024)
                mod_time = datetime.fromtimestamp(stat.st_mtime)
                age_hours = (datetime.now() - mod_time).total_seconds() / 3600
                
                print(f"   ✅ {name}: {size_mb:.2f}MB ({age_hours:.1f}小时前)")
            else:
                print(f"   ❌ {name}: 模型文件不存在")
                all_exist = False
        
        if all_exist:
            print(f"   🎉 所有模型就绪！")
        else:
            print(f"   ⚠️ 部分模型缺失，建议重新训练")
    
    def update_data(self, lottery_type='all'):
        """更新数据"""
        print(f"\n📥 开始更新{lottery_type}数据...")
        
        try:
            # 调用数据管理器
            from data_manager import LotteryDataManager
            
            manager = LotteryDataManager()
            
            if lottery_type in ['fc3d', 'all']:
                print("   🔄 更新FC3D数据...")
                try:
                    manager.incremental_update('fc3d')
                    print("   ✅ FC3D数据更新完成")
                except Exception as e:
                    print(f"   ❌ FC3D数据更新失败: {e}")
            
            if lottery_type in ['ssq', 'all']:
                print("   🔄 更新SSQ数据...")
                try:
                    manager.incremental_update('ssq')
                    print("   ✅ SSQ数据更新完成")
                except Exception as e:
                    print(f"   ❌ SSQ数据更新失败: {e}")
            
            print("   📊 更新后数据状态:")
            self.check_data_status()
            
        except ImportError:
            print("   ❌ 数据管理模块导入失败")
        except Exception as e:
            print(f"   ❌ 数据更新失败: {e}")
    
    def train_models(self, model_type='all'):
        """训练模型"""
        print(f"\n🚀 开始训练{model_type}模型...")
        
        try:
            if model_type == 'workflow':
                print("   🔬 运行完整工作流程验证...")
                result = subprocess.run([sys.executable, 'correct_lstm_workflow.py'], 
                                      capture_output=True, text=True, timeout=600)
            elif model_type in ('fc3d', 'ssq'):
                # 直接调用最终预测器的训练API，避免不必要的子进程与日志丢失
                from final_lottery_predictor import FinalLotteryPredictor
                predictor = FinalLotteryPredictor(seq_length=7)
                if model_type == 'fc3d':
                    data = predictor.load_fc3d_data()
                    if not data:
                        print("   ❌ 未能加载FC3D数据")
                        return
                    for position, series in [('hundreds', data['hundreds']), ('tens', data['tens']), ('units', data['units'])]:
                        predictor.train_model_on_all_data(f'fc3d_{position}', series, 10)
                else:  # ssq
                    data = predictor.load_ssq_data()
                    if not data:
                        print("   ❌ 未能加载SSQ数据")
                        return
                    predictor.train_model_on_all_data('ssq_blue', data['blue_ball'], 16)
                # 训练完成后生成并保存报告（包含已训练部分）
                predictor.generate_predictions_report()
                # 使用哑结果对象与子进程接口兼容
                class _Ok: returncode = 0; stderr = ''
                result = _Ok()
            else:
                print("   🎯 运行最终模型训练...")
                result = subprocess.run([sys.executable, 'final_lottery_predictor.py'], 
                                      capture_output=True, text=True, timeout=600)
            
            if result.returncode == 0:
                print("   ✅ 模型训练完成！")
                print("   📊 训练后模型状态:")
                self.check_model_status()
            else:
                print(f"   ❌ 模型训练失败:")
                print(result.stderr)
                
        except subprocess.TimeoutExpired:
            print("   ⏰ 训练超时，请检查系统资源")
        except Exception as e:
            print(f"   ❌ 训练失败: {e}")
    
    def quick_prediction(self):
        """快速预测"""
        print("\n⚡ 快速预测...")
        
        try:
            result = subprocess.run([sys.executable, 'quick_predict.py'], 
                                  capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                print(result.stdout)
            else:
                print(f"❌ 预测失败: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            print("⏰ 预测超时")
        except Exception as e:
            print(f"❌ 预测失败: {e}")
    
    
    def show_system_status(self):
        """显示系统状态"""
        print("\n📊 系统状态总览")
        print("-" * 50)
        
        # 数据状态
        self.check_data_status()
        
        # 模型状态
        self.check_model_status()
        
        # 预测结果状态
        if os.path.exists('final_predictions.json'):
            try:
                with open('final_predictions.json', 'r') as f:
                    results = json.load(f)
                
                pred_time = results.get('timestamp', '未知')
                print(f"\n🎯 最新预测:")
                print(f"   时间: {pred_time}")
                
                if 'fc3d' in results and results['fc3d']:
                    fc3d = results['fc3d']['fc3d_prediction']
                    print(f"   FC3D: {fc3d}")
                
                if 'ssq_blue' in results and results['ssq_blue']:
                    ssq = results['ssq_blue']['prediction']
                    print(f"   SSQ蓝球: {ssq:02d}")
                    
            except Exception as e:
                print(f"\n❌ 预测结果读取失败: {e}")
        else:
            print(f"\n⚠️ 未找到预测结果文件")
        
        # 磁盘空间
        import shutil
        total, used, free = shutil.disk_usage('.')
        free_gb = free / (1024**3)
        print(f"\n💾 磁盘空间: {free_gb:.2f}GB 可用")
    
    
    def get_user_input(self, prompt="请选择"):
        """获取用户输入"""
        try:
            choice = input(f"\n{prompt} (输入数字): ").strip()
            return choice
        except KeyboardInterrupt:
            print("\n\n👋 用户中断，退出系统")
            sys.exit(0)
        except EOFError:
            print("\n\n👋 输入结束，退出系统")
            sys.exit(0)
    
    def run(self):
        """运行管理系统"""
        while True:
            self.display_header()
            self.display_main_menu()
            
            choice = self.get_user_input("请选择功能")
            
            if choice == '0':
                print("\n👋 感谢使用彩票预测管理系统！")
                break
                
            elif choice == '1':  # 数据管理
                while True:
                    self.display_header()
                    self.display_data_menu()
                    data_choice = self.get_user_input("请选择数据操作")
                    
                    if data_choice == '0':
                        break
                    elif data_choice == '1':
                        self.check_data_status()
                        input("\n按回车继续...")
                    elif data_choice == '2':
                        self.update_data('all')
                        input("\n按回车继续...")
                    else:
                        print("\n❌ 无效选择")
                        time.sleep(1)
            
            elif choice == '2':  # 模型训练
                while True:
                    self.display_header()
                    self.display_training_menu()
                    train_choice = self.get_user_input("请选择训练操作")
                    
                    if train_choice == '0':
                        break
                    elif train_choice == '1':
                        self.check_model_status()
                        input("\n按回车继续...")
                    elif train_choice == '2':
                        self.train_models('all')
                        input("\n按回车继续...")
                    elif train_choice == '3':
                        self.train_models('fc3d')
                        input("\n按回车继续...")
                    elif train_choice == '4':
                        self.train_models('ssq')
                        input("\n按回车继续...")
                    else:
                        print("\n❌ 无效选择")
                        time.sleep(1)
            
            elif choice == '3':  # 预测分析
                while True:
                    self.display_header()
                    self.display_prediction_menu()
                    pred_choice = self.get_user_input("请选择预测操作")
                    
                    if pred_choice == '0':
                        break
                    elif pred_choice == '1':
                        self.quick_prediction()
                        input("\n按回车继续...")
                    elif pred_choice == '2':
                        self.train_models('all')  # 生成详细报告（会重新训练）
                        input("\n按回车继续...")
                    else:
                        print("\n❌ 无效选择")
                        time.sleep(1)
            
            elif choice == '4':  # 系统状态
                self.show_system_status()
                input("\n按回车继续...")
            
            # 工具箱菜单移除，保留非交互CLI参数调用
            
            else:
                print("\n❌ 无效选择，请重新输入")
                time.sleep(1)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="彩票预测管理系统 - 交互式与非交互式CLI")
    parser.add_argument("--train", choices=["fc3d", "ssq", "all"], help="训练指定模型：fc3d/ssq/all")
    parser.add_argument("--status", action="store_true", help="显示系统状态（数据/模型/预测）")
    parser.add_argument("--update-data", choices=["fc3d", "ssq", "all"], dest="update_data", help="更新数据：fc3d/ssq/all")
    parser.add_argument("--quick-predict", action="store_true", dest="quick_predict", help="执行快速预测")
    args = parser.parse_args()

    system = LotteryManagementSystem()

    # 非交互式模式：任一参数被指定则按顺序执行并退出
    if any([args.train, args.status, args.update_data, args.quick_predict]):
        if args.update_data:
            system.update_data(args.update_data)
        if args.train:
            system.train_models(args.train)
        if args.status:
            system.show_system_status()
        if args.quick_predict:
            system.quick_prediction()
        return

    # 交互式模式
    system.run()

if __name__ == "__main__":
    main()
