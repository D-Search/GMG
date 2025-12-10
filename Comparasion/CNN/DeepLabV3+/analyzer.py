import os
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from glob import glob

class CrossValidationAnalyzer:
    """交叉验证结果分析器"""
    
    def __init__(self, base_dir=None):
        self.base_dir = base_dir
        self.all_folds_data = []
        self.summary = {}
        
    def load_fold_results(self, fold_dirs=None, json_filename="training_metrics.json"):
        """
        从fold目录加载结果文件
        
        Args:
            fold_dirs: fold目录路径列表，如果为None则自动查找
            json_filename: JSON结果文件名
        """
        if fold_dirs is None:
            if self.base_dir:
                # 查找所有fold目录
                fold_dirs = sorted(glob(os.path.join(self.base_dir, "fold_*")))
            else:
                raise ValueError("请提供base_dir或fold_dirs")
        
        print(f"找到 {len(fold_dirs)} 个fold目录:")
        for fold_dir in fold_dirs:
            print(f"  - {os.path.basename(fold_dir)}")
        
        # 加载每个fold的JSON文件
        for i, fold_dir in enumerate(fold_dirs):
            json_path = os.path.join(fold_dir, json_filename)
            
            if not os.path.exists(json_path):
                print(f"警告: 在 {fold_dir} 中未找到 {json_filename}")
                continue
            
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                data['file_path'] = json_path
                data['fold_dir'] = fold_dir
                data['fold_number'] = i + 1  # 从1开始编号
                
                # 如果JSON中已经有fold_idx，使用它
                if 'fold_idx' in data:
                    data['fold_number'] = data['fold_idx'] + 1
                
                self.all_folds_data.append(data)
                print(f"成功加载折 {data['fold_number']}: {json_path}")
            except Exception as e:
                print(f"加载文件 {json_path} 失败: {e}")
        
        return len(self.all_folds_data)
    
    def load_specific_folds(self):
        """专门为你的目录结构设计的加载方法"""
        if not self.base_dir:
            raise ValueError("请先设置base_dir")
        
        all_fold_dirs = []
        for i in range(1, 6):  # fold_1 到 fold_5
            fold_dir = os.path.join(self.base_dir, f"fold_{i}")
            if os.path.exists(fold_dir):
                all_fold_dirs.append(fold_dir)
            else:
                print(f"警告: 未找到目录 {fold_dir}")
        
        return self.load_fold_results(all_fold_dirs)
    
    # 分析函数（保持不变）
    def analyze_all_folds(self):
        """分析所有折的结果"""
        if not self.all_folds_data:
            print("没有加载到任何数据")
            return None
        
        n_folds = len(self.all_folds_data)
        print(f"\n开始分析 {n_folds} 折结果...")
        
        # 提取关键指标
        analysis = {
            'fold_details': self.all_folds_data,
            'n_folds': n_folds,
            'metrics_summary': {}
        }
        
        # 所有可用的指标名称
        metric_categories = ['val', 'test']
        metric_names = ['mdice', 'miou', 'precision', 'recall', 'specificity', 'accuracy', 'auc_pr']
        
        # 为每个指标计算统计量
        for category in metric_categories:
            for metric in metric_names:
                key = f'{category}_{metric}' if metric != 'miou' else f'{category}_iou'
                values = []
                for fold_data in self.all_folds_data:
                    metrics_key = f'{category}_metrics'
                    if metrics_key in fold_data and metric in fold_data[metrics_key]:
                        values.append(fold_data[metrics_key][metric])
                
                if values:
                    analysis['metrics_summary'][key] = {
                        'values': values,
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values),
                        'median': np.median(values)
                    }
        
        # 提取验证损失
        val_losses_list = [fold_data['val_losses'] for fold_data in self.all_folds_data]
        train_losses_list = [fold_data['train_losses'] for fold_data in self.all_folds_data]
        
        # 找到最佳验证IoU和对应的测试IoU
        best_val_miou = []
        test_mdice = []
        best_epochs = []
        
        for fold_data in self.all_folds_data:
            best_val_miou.append(fold_data['best_val_miou'])
            test_mdice.append(fold_data['test_metrics']['mdice'])
            best_epochs.append(fold_data['best_epoch'])
        
        analysis['training_curves'] = {
            'val_losses': val_losses_list,
            'train_losses': train_losses_list
        }
        
        analysis['key_results'] = {
            'best_val_miou': best_val_miou,
            'test_mdice': test_mdice,
            'best_epochs': best_epochs
        }
        
        self.summary = analysis
        return analysis
    
    def generate_report(self, output_dir=None):
        """生成分析报告"""
        if not self.summary:
            print("请先运行 analyze_all_folds()")
            return
        
        # 设置输出目录
        if output_dir is None:
            if self.base_dir:
                output_dir = os.path.join(self.base_dir, "cv_analysis")
            else:
                output_dir = './cv_analysis'
        
        os.makedirs(output_dir, exist_ok=True)
        print(f"报告将保存到: {output_dir}")
        
        # 1. 保存JSON格式的详细报告
        json_path = os.path.join(output_dir, 'cross_validation_analysis.json')
        
        # 创建可序列化的summary
        summary_serializable = {
            'n_folds': self.summary['n_folds'],
            'fold_details': [],
            'metrics_summary': {},
            'key_results': {
                'best_val_miou': [float(x) for x in self.summary['key_results']['best_val_miou']],
                'test_mdice': [float(x) for x in self.summary['key_results']['test_mdice']],
                'best_epochs': [int(x) for x in self.summary['key_results']['best_epochs']]
            }
        }
        
        # 处理fold_details
        for fold_data in self.summary['fold_details']:
            serializable_fold = {}
            for key, value in fold_data.items():
                if key not in ['file_path', 'fold_dir']:  # 跳过路径信息
                    if isinstance(value, (np.float32, np.float64)):
                        serializable_fold[key] = float(value)
                    elif isinstance(value, np.ndarray):
                        serializable_fold[key] = [float(x) for x in value]
                    else:
                        serializable_fold[key] = value
            summary_serializable['fold_details'].append(serializable_fold)
        
        # 处理metrics_summary
        for key, stats in self.summary['metrics_summary'].items():
            summary_serializable['metrics_summary'][key] = {
                'mean': float(stats['mean']),
                'std': float(stats['std']),
                'min': float(stats['min']),
                'max': float(stats['max']),
                'median': float(stats['median'])
            }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(summary_serializable, f, indent=4, ensure_ascii=False)
        print(f"详细报告已保存: {json_path}")
        
        # 2. 生成文本报告
        txt_path = os.path.join(output_dir, 'cross_validation_summary.txt')
        self._generate_text_report(txt_path)
        
        # 3. 生成Excel报告
        self._generate_excel_report(output_dir)
        
        # 4. 生成可视化图表
        self._generate_visualizations(output_dir)
    
    def _generate_text_report(self, txt_path):
        """生成文本报告"""
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("五折交叉验证结果分析报告\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"数据集: 共 {len(self.all_folds_data)} 折\n")
            if self.all_folds_data:
                f.write(f"训练epoch数: {len(self.all_folds_data[0]['train_losses'])}\n\n")
            
            f.write("各折关键结果:\n")
            f.write("-"*70 + "\n")
            for fold_data in self.all_folds_data:
                fold_num = fold_data.get('fold_number', 'N/A')
                f.write(f"折 {fold_num}:\n")
                f.write(f"  最佳验证IoU: {fold_data.get('best_val_miou', 0):.6f} (epoch {fold_data.get('best_epoch', 0)})\n")
                f.write(f"  测试集mDice: {fold_data['test_metrics']['mdice']:.6f}\n")
                
                # 验证集指标
                if 'best_val_metrics' in fold_data:
                    f.write("  验证集指标 (最佳epoch):\n")
                    for metric, value in fold_data['best_val_metrics'].items():
                        f.write(f"    {metric}: {value:.6f}\n")
                
                # 测试集指标
                if 'test_metrics' in fold_data:
                    f.write("  测试集指标:\n")
                    for metric, value in fold_data['test_metrics'].items():
                        f.write(f"    {metric}: {value:.6f}\n")
                f.write("\n")
            
            f.write("统计汇总:\n")
            f.write("-"*70 + "\n")
            
            # 测试集指标汇总
            test_metrics = ['test_mdice', 'test_iou', 'test_precision', 'test_recall','test_specificity','test_accuracy', 'test_auc_pr']
            
            for metric_key in test_metrics:
                if metric_key in self.summary['metrics_summary']:
                    stats = self.summary['metrics_summary'][metric_key]
                    f.write(f"{metric_key}:\n")
                    f.write(f"  均值: {stats['mean']:.6f} ± {stats['std']:.6f}\n")
                    f.write(f"  范围: [{stats['min']:.6f}, {stats['max']:.6f}]\n")
                    f.write(f"  中位数: {stats['median']:.6f}\n\n")
            
            # 关键指标对比
            f.write("关键指标对比:\n")
            f.write("-"*70 + "\n")
            f.write(f"最佳验证IoU (平均): {np.mean(self.summary['key_results']['best_val_miou']):.6f} ± {np.std(self.summary['key_results']['best_val_miou']):.6f}\n")
            f.write(f"测试集mDice (平均): {np.mean(self.summary['key_results']['test_mdice']):.6f} ± {np.std(self.summary['key_results']['test_mdice']):.6f}\n")
            f.write(f"最佳epoch (平均): {np.mean(self.summary['key_results']['best_epochs']):.1f} ± {np.std(self.summary['key_results']['best_epochs']):.1f}\n")
        
        print(f"文本报告已保存: {txt_path}")
    
    def _generate_excel_report(self, output_dir):
        """生成Excel格式报告"""
        try:
            # 创建DataFrame
            data = []
            for fold_data in self.all_folds_data:
                row = {
                    'fold': fold_data['fold_number'],
                    'best_val_miou': fold_data['best_val_miou'],  # 添加这一行
                    'test_mdice': fold_data['test_metrics']['mdice'],
                    'best_epoch': fold_data['best_epoch']
                }
                
                # 添加验证集指标
                if 'best_val_metrics' in fold_data:
                    for metric, value in fold_data['best_val_metrics'].items():
                        row[f'val_{metric}'] = value
                
                # 添加测试集指标
                if 'test_metrics' in fold_data:
                    for metric, value in fold_data['test_metrics'].items():
                        row[f'test_{metric}'] = value
                
                data.append(row)
            
            df = pd.DataFrame(data)
            
            # 添加统计行
            stats_row = {'fold': '统计'}
            for col in df.columns:
                if col != 'fold' and pd.api.types.is_numeric_dtype(df[col]):
                    stats_row[col + '_mean'] = df[col].mean()
                    stats_row[col + '_std'] = df[col].std()
                    stats_row[col + '_min'] = df[col].min()
                    stats_row[col + '_max'] = df[col].max()
            
            df_stats = pd.DataFrame([stats_row])
            df = pd.concat([df, df_stats], ignore_index=True)
            
            excel_path = os.path.join(output_dir, 'cross_validation_results.xlsx')
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='结果汇总', index=False)
                
                # 添加详细指标表
                summary_data = []
                for metric_name, stats in self.summary['metrics_summary'].items():
                    summary_data.append({
                        '指标': metric_name,
                        '均值': stats['mean'],
                        '标准差': stats['std'],
                        '最小值': stats['min'],
                        '最大值': stats['max'],
                        '中位数': stats['median']
                    })
                
                df_summary = pd.DataFrame(summary_data)
                df_summary.to_excel(writer, sheet_name='指标统计', index=False)
            
            print(f"Excel报告已保存: {excel_path}")
            
        except Exception as e:
            print(f"生成Excel报告失败: {e}")
    
    def _generate_visualizations(self, output_dir):
        """生成可视化图表"""
        mpl.rcParams['axes.unicode_minus'] = False
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, axes = plt.subplots(2, 1, figsize=(15, 12))
        
        # 1. 各折测试mDice对比
        ax1 = axes[0]
        test_dice_values = self.summary['key_results']['test_mdice']
        folds = range(1, len(test_dice_values) + 1)

        # 修改为折线图
        line = ax1.plot(folds, test_dice_values, marker='o', markersize=8, 
                        linewidth=2, color='blue', alpha=0.8, label='Test mDice')

        mean_val = np.mean(test_dice_values)
        std_val = np.std(test_dice_values)

        # 保持均值和标准差线
        ax1.axhline(y=mean_val, color='green', linestyle='--', linewidth=2, 
                label=f'Mean: {mean_val:.4f}')
        ax1.fill_between([0.5, len(folds) + 0.5], 
                        mean_val - std_val, 
                        mean_val + std_val, 
                        color='lightgreen', alpha=0.1, 
                        label=f'±1std: {std_val:.4f}')

        # 添加数据点标签（可选）
        for i, (fold, val) in enumerate(zip(folds, test_dice_values)):
            ax1.text(fold, val + 0.005, f'{val:.4f}', 
                    ha='center', va='bottom', fontsize=9)

        ax1.set_xlabel('Fold', fontsize=12)
        ax1.set_ylabel('mDice of Test Set', fontsize=12)
        ax1.set_title('Comparison of Test mDice Across Folds', fontsize=14)
        ax1.set_ylim(0.6, 0.9)
        ax1.set_xlim(0.5, len(folds) + 0.5)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 损失曲线对比
        ax2 = axes[1]
        if self.all_folds_data:
            # 计算平均训练损失
            all_train_losses = np.array([fold_data['train_losses'][:80] for fold_data in self.all_folds_data 
                                        if len(fold_data['train_losses']) >= 80])
            if len(all_train_losses) > 0:
                mean_train_losses = np.mean(all_train_losses, axis=0)
                ax2.plot(range(1, 81), mean_train_losses, color='red', linewidth=2, label='Average Training Losses')
            #计算平均验证损失
            all_val_losses=np.array([fold_data['val_losses'][:80] for fold_data in self.all_folds_data 
                                        if len(fold_data['val_losses']) >= 80])
            if len(all_val_losses) > 0:
                mean_val_losses = np.mean(all_val_losses, axis=0)
                ax2.plot(range(1, 81), mean_val_losses, color='blue', linewidth=2, label='Average Validation Losses')
            
            ax2.set_xlabel('Epoch', fontsize=12)
            ax2.set_ylabel('Loss', fontsize=12)
            ax2.set_title('Loss curves', fontsize=14)
            ax2.set_yscale('log')  # 对数坐标更好地显示变化
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        
        plt.tight_layout()
        
        # 保存图片
        img_path = os.path.join(output_dir, 'cross_validation_analysis.png')
        plt.savefig(img_path, dpi=300, bbox_inches='tight')
        print(f"可视化图表已保存: {img_path}")
        
        plt.show()


# 使用示例
def main():
    """主函数 - 针对你的目录结构"""
    
    # 你的base_dir应该设置为 output_BUSI 的路径
    # 例如: base_dir = "/path/to/output_BUSI"
    
    base_dir = "Comparasion/CNN/DeepLabV3+/output_BUSI"  # 请修改为你的实际路径
    
    # 创建分析器
    analyzer = CrossValidationAnalyzer(base_dir=base_dir)
    
    print("="*70)
    print("开始加载五折交叉验证结果...")
    print("="*70)
    
    # 方法1: 自动查找所有fold目录
    n_folds = analyzer.load_specific_folds()
    
    if n_folds > 0:
        print(f"\n成功加载 {n_folds} 折数据")
        
        # 分析结果
        print("\n" + "="*70)
        print("开始分析结果...")
        print("="*70)
        analyzer.analyze_all_folds()
        
        # 生成报告
        print("\n" + "="*70)
        print("生成分析报告...")
        print("="*70)
        analyzer.generate_report()
        
        # 打印关键统计信息
        print("\n" + "="*70)
        print("关键统计信息:")
        print("="*70)
        
        if 'metrics_summary' in analyzer.summary:
            test_mdice_stats = analyzer.summary['metrics_summary'].get('test_dice', {})
            if test_mdice_stats:
                print(f"测试集mDice: {test_mdice_stats['mean']:.6f} ± {test_mdice_stats['std']:.6f}")
                print(f"范围: [{test_mdice_stats['min']:.6f}, {test_mdice_stats['max']:.6f}]")
            
            val_iou_stats = analyzer.summary['metrics_summary'].get('val_iou', {})
            if val_iou_stats:
                print(f"验证集IoU: {val_iou_stats['mean']:.6f} ± {val_iou_stats['std']:.6f}")
    else:
        print("未找到任何有效的fold数据")

if __name__ == "__main__":
    main()