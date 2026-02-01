"""
main.py - 主程序入口
=============================================

电池仿真系统主入口，协调所有模块运行并生成完整的分析图表。

模块依赖:
---------
- simulation_core.py: 核心求解器
- battery_physics.py: 电池物理模型
- power_profile.py: 功耗模型
- visualization_basic.py: 基础图表 (Fig1-4)
- visualization_advanced.py: 高级图表 (Fig5-9)
- analysis_special_cases.py: 特殊场景分析

使用方法:
---------
    # 生成所有图表
    python main.py
    
    # 仅生成基础图表
    python main.py --basic
    
    # 仅生成高级图表
    python main.py --advanced

作者: MCM2026 Team
更新: 2026-01-31
"""

import sys
import os
from datetime import datetime

# 确保输出目录存在
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def print_banner():
    """打印启动横幅"""
    banner = """
    ╔═══════════════════════════════════════════════╗
    ║  Battery Life Simulation & Analysis System    ║
    ╚═══════════════════════════════════════════════╝
    """
    print(banner)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output directory: {os.path.abspath(OUTPUT_DIR)}/\n")


def run_basic_visualization():
    """运行基础可视化 (Fig1-4)"""
    print("\n" + "="*50)
    print("PHASE 1: Basic Visualization")
    print("="*50)
    
    try:
        from visualization_basic import generate_all_basic_figures
        generate_all_basic_figures()
        return True
    except Exception as e:
        print(f"✗ Error in basic visualization: {e}")
        return False


def run_advanced_visualization():
    """运行高级可视化 (Fig5-9)"""
    print("\n" + "="*50)
    print("PHASE 2: Advanced Visualization")
    print("="*50)
    
    try:
        from visualization_advanced import generate_all_advanced_figures
        generate_all_advanced_figures()
        return True
    except Exception as e:
        print(f"✗ Error in advanced visualization: {e}")
        return False


def run_special_analysis():
    """运行特殊场景分析"""
    print("\n" + "="*50)
    print("PHASE 3: Special Case Analysis")
    print("="*50)
    
    try:
        from analysis_special_cases import (
            analyze_low_temp_performance,
            analyze_aging_factors
        )
        
        print("\nRunning low temperature analysis...")
        analyze_low_temp_performance()
        
        print("\nRunning aging factors analysis...")
        analyze_aging_factors()
        
        return True
    except Exception as e:
        print(f"✗ Error in special analysis: {e}")
        return False


def print_summary(basic_ok, advanced_ok, special_ok):
    """打印执行摘要"""
    print("\n" + "="*50)
    print("EXECUTION SUMMARY")
    print("="*50)
    
    status_basic = "✓ Complete" if basic_ok else "✗ Failed"
    status_advanced = "✓ Complete" if advanced_ok else "✗ Failed"
    status_special = "✓ Complete" if special_ok else "✗ Failed"
    
    print(f"Basic Visualization:    {status_basic}")
    print(f"Advanced Visualization: {status_advanced}")
    print(f"Special Analysis:       {status_special}")
    
    if all([basic_ok, advanced_ok, special_ok]):
        print("\n✓ All tasks completed successfully!")
        print(f"\nGenerated figures are in: {os.path.abspath(OUTPUT_DIR)}/")
        
        # 列出生成的文件
        if os.path.exists(OUTPUT_DIR):
            files = [f for f in os.listdir(OUTPUT_DIR) 
                    if f.endswith('.png')]
            if files:
                print(f"\nGenerated {len(files)} figure(s):")
                for f in sorted(files):
                    size_kb = os.path.getsize(
                        os.path.join(OUTPUT_DIR, f)
                    ) / 1024
                    print(f"  • {f} ({size_kb:.1f} KB)")
    else:
        print("\n⚠ Some tasks failed. Please check the errors above.")
    
    print(f"\nFinished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def main():
    """主函数"""
    print_banner()
    
    # 解析命令行参数
    run_basic = True
    run_advanced = True
    run_special = True
    
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg == '--basic':
            run_advanced = False
            run_special = False
        elif arg == '--advanced':
            run_basic = False
            run_special = False
        elif arg == '--special':
            run_basic = False
            run_advanced = False
        elif arg == '--help':
            print("Usage:")
            print("  python main.py            # Run all")
            print("  python main.py --basic    # Only basic figures")
            print("  python main.py --advanced # Only advanced figures")
            print("  python main.py --special  # Only special analysis")
            return
    
    # 执行各阶段
    basic_ok = run_basic_visualization() if run_basic else None
    advanced_ok = run_advanced_visualization() if run_advanced else None
    special_ok = run_special_analysis() if run_special else None
    
    # 打印摘要
    print_summary(
        basic_ok if run_basic else True,
        advanced_ok if run_advanced else True,
        special_ok if run_special else True
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
