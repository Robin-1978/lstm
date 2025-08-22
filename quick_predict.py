#!/usr/bin/env python3
"""
彩票预测快速使用脚本
运行此脚本即可获得最新预测结果
"""

import sys
import os
import json
from datetime import datetime

def quick_predict():
    """快速预测并显示结果"""
    
    print("🎯 彩票预测系统 - 快速预测")
    print("=" * 50)
    
    # 检查模型文件是否存在
    model_files = [
        'model/final_fc3d_hundreds_lstm.pth',
        'model/final_fc3d_tens_lstm.pth', 
        'model/final_fc3d_units_lstm.pth',
        'model/final_ssq_blue_lstm.pth'
    ]
    
    missing_models = [f for f in model_files if not os.path.exists(f)]
    
    if missing_models:
        print("❌ 缺少训练好的模型文件:")
        for f in missing_models:
            print(f"   - {f}")
        print("\n请先运行: python final_lottery_predictor.py")
        return
    
    # 检查最新预测结果
    if os.path.exists('final_predictions.json'):
        try:
            with open('final_predictions.json', 'r') as f:
                results = json.load(f)
            
            print("📄 最新预测结果:")
            print(f"   预测时间: {results.get('timestamp', '未知')}")
            
            # FC3D预测
            if 'fc3d' in results and results['fc3d']:
                fc3d = results['fc3d']
                print(f"\n🎲 福彩3D预测:")
                print(f"   号码: {fc3d['fc3d_prediction']}")
                print(f"   置信度: {fc3d['confidence_pcts']}")
                if 'top_alternatives' in fc3d:
                    ta = fc3d['top_alternatives']
                    def fmt_top3(items):
                        return ', '.join([f"{int(k)}({v*100:.1f}%)" for k,v in items])
                    print("   Top3 备选:")
                    for label, key in [("百位", 'hundreds'), ("十位", 'tens'), ("个位", 'units')]:
                        if key in ta and ta[key]:
                            print(f"     {label}: {fmt_top3(ta[key])}")
                print(f"   平均置信度: {fc3d['avg_confidence']*100:.1f}%")
                print(f"   数据截止: {fc3d['last_draw_date']}")
            
            # SSQ蓝球预测  
            if 'ssq_blue' in results and results['ssq_blue']:
                ssq = results['ssq_blue']
                print(f"\n🔵 双色球蓝球预测:")
                print(f"   号码: {ssq['prediction']:02d}")
                print(f"   置信度: {ssq['confidence_pct']}")
                if 'top_3_predictions' in ssq:
                    print("   Top3 备选:")
                    for i, (num, prob) in enumerate(ssq['top_3_predictions']):
                        print(f"     {i+1}. {int(num):02d} ({prob*100:.1f}%)")
                print(f"   数据截止: {ssq['last_draw_date']}")
            
            print(f"\n💡 说明:")
            print(f"   - 基于正确的机器学习工作流程")
            print(f"   - 模型使用全部历史数据训练")
            print(f"   - 概率分布均匀，无验证集偏见")
            print(f"   - 仅供学习研究，请理性对待结果")
            
        except Exception as e:
            print(f"❌ 读取预测结果失败: {e}")
            print("请运行: python final_lottery_predictor.py")
    else:
        print("📄 未找到预测结果文件")
        print("正在运行完整预测...")
        
        # 运行完整预测
        try:
            import subprocess
            result = subprocess.run([sys.executable, 'final_lottery_predictor.py'], 
                                  capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                print("✅ 预测完成！")
                # 递归调用显示结果
                quick_predict()
            else:
                print(f"❌ 预测失败: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            print("❌ 预测超时，请手动运行: python final_lottery_predictor.py")
        except Exception as e:
            print(f"❌ 运行预测失败: {e}")
            print("请手动运行: python final_lottery_predictor.py")

if __name__ == "__main__":
    quick_predict()




