# Modified for npmvslam. See NOTICE for attribution and changes.
import os
import glob
import json
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import lpips


class MetricsEvaluator:
    """神经 SLAM 渲染质量标准评估器 (底层运算核心)"""

    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"[NPMV-SLAM] 初始化评估引擎... 当前计算设备: {self.device}")

        # 初始化张量域限制在 [0, 1] 的基础指标
        self.psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)

        # 初始化 LPIPS (VGG)
        self.lpips_metric = lpips.LPIPS(net='vgg').to(self.device)
        self.lpips_metric.eval()

    def evaluate(self, pred_tensor, gt_tensor):
        """单帧前向指标推断"""
        with torch.no_grad():
            psnr_val = self.psnr_metric(pred_tensor, gt_tensor).item()
            ssim_val = self.ssim_metric(pred_tensor, gt_tensor).item()

            # LPIPS 必须将值域从 [0, 1] 映射到 [-1, 1]
            pred_lpips = pred_tensor * 2.0 - 1.0
            gt_lpips = gt_tensor * 2.0 - 1.0
            lpips_val = self.lpips_metric(pred_lpips, gt_lpips).item()

        return psnr_val, ssim_val, lpips_val


def load_image_as_tensor(img_path):
    """工程流形加载：读取图片并转换为 [1, C, H, W] 的标准归一化张量"""
    img = Image.open(img_path).convert('RGB')
    # 转换为 numpy 数组并归一化到 [0, 1]
    img_np = np.array(img, dtype=np.float32) / 255.0
    # 调整通道顺序为 (C, H, W) 并增加 Batch 维度 (1, C, H, W)
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    return img_tensor


def main():
    # 1. 命令行接口定义
    parser = argparse.ArgumentParser(description="NPMV-SLAM 新视角合成质量自动化评估模块")
    parser.add_argument('--pred_dir', type=str, required=True, help="你的模型渲染结果文件夹路径")
    parser.add_argument('--gt_dir', type=str, required=True, help="Ground Truth 真值图像文件夹路径")
    parser.add_argument('--output', type=str, default='metrics_report.json', help="输出的统计报告文件名")
    parser.add_argument('--device', type=str, default='cuda', help="计算设备 (cuda 或 cpu)")
    args = parser.parse_args()

    # 2. 严密的路径检验
    if not os.path.exists(args.pred_dir) or not os.path.exists(args.gt_dir):
        raise FileNotFoundError("错误：预测文件夹或 GT 文件夹不存在，请检查路径！")

    # 提取渲染文件夹下的所有图片 (支持 png 和 jpg)
    pred_files = sorted(glob.glob(os.path.join(args.pred_dir, '*.png')) +
                        glob.glob(os.path.join(args.pred_dir, '*.jpg')))

    if len(pred_files) == 0:
        raise ValueError(f"错误：在 {args.pred_dir} 中未找到任何图像文件！")

    # 3. 初始化评估引擎与缓存
    evaluator = MetricsEvaluator(device=args.device)
    results_history = {"PSNR": [], "SSIM": [], "LPIPS": []}

    print(f"\n[NPMV-SLAM] 开始评测轨迹，共检测到 {len(pred_files)} 帧渲染图像...")

    # 4. 遍历计算循环
    for pred_path in tqdm(pred_files, desc="评估进度"):
        filename = os.path.basename(pred_path)
        gt_path = os.path.join(args.gt_dir, filename)

        # 严格对齐检验：如果 GT 里面没有同名文件，直接报错，防止错位计算
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"严重错误：在 GT 文件夹中找不到对应的真值图像 {filename}！请检查数据对齐。")

        # 加载张量并推送到 GPU
        pred_tensor = load_image_as_tensor(pred_path).to(evaluator.device)
        gt_tensor = load_image_as_tensor(gt_path).to(evaluator.device)

        # 核心解算
        p, s, l = evaluator.evaluate(pred_tensor, gt_tensor)

        results_history["PSNR"].append(p)
        results_history["SSIM"].append(s)
        results_history["LPIPS"].append(l)

    # 5. 计算代数平均值 (这就是你要填入大论文表格的最终数据)
    avg_psnr = np.mean(results_history["PSNR"])
    avg_ssim = np.mean(results_history["SSIM"])
    avg_lpips = np.mean(results_history["LPIPS"])

    final_report = {
        "Dataset_Info": {
            "Total_Frames_Evaluated": len(pred_files),
            "Pred_Directory": args.pred_dir,
            "GT_Directory": args.gt_dir
        },
        "Average_Metrics": {
            "PSNR": round(avg_psnr, 3),
            "SSIM": round(avg_ssim, 4),
            "LPIPS": round(avg_lpips, 4)
        }
    }

    # 6. 终端高亮打印与落盘保存
    print("\n" + "=" * 50)
    print(" NVS 评测完成 (NPMV-SLAM) - 最终平均指标")
    print("=" * 50)
    print(f" PSNR  (↑) : {final_report['Average_Metrics']['PSNR']} dB")
    print(f" SSIM  (↑) : {final_report['Average_Metrics']['SSIM']}")
    print(f" LPIPS (↓) : {final_report['Average_Metrics']['LPIPS']}")
    print("=" * 50)

    with open(args.output, 'w') as f:
        json.dump(final_report, f, indent=4)
    print(f"\n[+] 详细实验报告已保存至: {args.output}")


if __name__ == '__main__':
    main()