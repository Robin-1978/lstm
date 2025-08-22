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
    
    # 优先加载现有权重并直接推理；只有在所有权重均缺失时才提示完整训练
    model_files = [
        'model/final_fc3d_hundreds_lstm.pth',
        'model/final_fc3d_tens_lstm.pth', 
        'model/final_fc3d_units_lstm.pth',
        'model/final_ssq_blue_lstm.pth'
    ]
    has_any_weight = any(os.path.exists(f) for f in model_files)
    
    # 若已有预测结果文件，直接展示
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
        if has_any_weight:
            # 直接加载权重并推理，快速生成结果文件
            try:
                from final_lottery_predictor import FinalLotteryPredictor
                predictor = FinalLotteryPredictor(seq_length=7)
                predictor.load_models_from_weights()
                # 若部分权重缺失，尽可能输出已加载模型的预测
                results = predictor.generate_predictions_report()
                with open('final_predictions.json', 'w') as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                print("✅ 已基于现有权重生成最新预测！")
                quick_predict()
            except Exception as e:
                print(f"❌ 加载权重推理失败: {e}")
                print("请手动运行: python final_lottery_predictor.py 进行完整训练")
        else:
            print("❌ 未检测到任何模型权重。为避免长时间阻塞，快速预测不自动触发训练。")
            print("请先运行: python final_lottery_predictor.py 完整训练后再试。")

if __name__ == "__main__":
    quick_predict()




