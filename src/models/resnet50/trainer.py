"""
ResNet50训练器
"""

import os
import time
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from .model import ResNet50Model
from ...utils.logger import setup_logger

logger = setup_logger(__name__)


class ResNet50Trainer:
    """ResNet50模型训练器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化训练器
        
        Args:
            config: 训练配置字典
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        
        # 训练历史
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.learning_rates = []
        
        # 其他属性
        self.best_val_acc = 0.0
        self.start_epoch = 0
        
        self._setup_training()
        
        logger.info(f"ResNet50训练器初始化完成，使用设备: {self.device}")
    
    def _setup_training(self):
        """设置训练组件"""
        # 创建模型
        model_config = {
            'name': 'ResNet50',
            'model_file': '',  # 训练时不需要加载
            'input_size': self.config.get('input_size', [224, 224]),
            'classes': self.config.get('classes', []),
            'classes_zh': self.config.get('classes_zh', [])
        }
        
        self.model = ResNet50Model(model_config)
        self.model._create_model_for_training(
            num_classes=len(self.config.get('classes', [])),
            pretrained=self.config.get('pretrained', True),
            freeze_backbone=self.config.get('freeze_backbone', True)
        )
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 优化器
        optimizer_name = self.config.get('optimizer', 'adam').lower()
        learning_rate = self.config.get('learning_rate', 0.001)
        weight_decay = self.config.get('weight_decay', 1e-4)
        
        if optimizer_name == 'adam':
            self.optimizer = optim.Adam(
                self.model.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'sgd':
            self.optimizer = optim.SGD(
                self.model.model.parameters(),
                lr=learning_rate,
                momentum=0.9,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"不支持的优化器: {optimizer_name}")
        
        # 学习率调度器
        scheduler_config = self.config.get('scheduler', {})
        scheduler_type = scheduler_config.get('type', 'step')
        
        if scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.get('step_size', 10),
                gamma=scheduler_config.get('gamma', 0.1)
            )
        elif scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('num_epochs', 20)
            )
        elif scheduler_type == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=scheduler_config.get('factor', 0.5),
                patience=scheduler_config.get('patience', 5)
            )
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[float, float]:
        """
        训练一个epoch
        
        Args:
            train_loader: 训练数据加载器
            epoch: 当前epoch
            
        Returns:
            Tuple: (平均损失, 准确率)
        """
        self.model.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model.model(images)
            loss = self.criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # 打印进度
            if batch_idx % self.config.get('print_freq', 10) == 0:
                logger.info(f'Epoch [{epoch+1}] Batch [{batch_idx}/{len(train_loader)}], '
                          f'Loss: {loss.item():.4f}, '
                          f'Acc: {100. * correct / total:.2f}%')
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        验证模型
        
        Args:
            val_loader: 验证数据加载器
            
        Returns:
            Tuple: (平均损失, 准确率)
        """
        self.model.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: Optional[DataLoader] = None,
              num_epochs: Optional[int] = None) -> str:
        """
        训练模型
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 训练轮数
            
        Returns:
            str: 最佳模型保存路径
        """
        num_epochs = num_epochs or self.config.get('num_epochs', 20)
        save_dir = self.config.get('save_dir', 'models/resnet50')
        # 统一使用os.path.join处理路径
        save_dir = os.path.normpath(save_dir)
        os.makedirs(save_dir, exist_ok=True)
        
        logger.info(f"开始训练，共 {num_epochs} 个epoch...")
        logger.info("=" * 50)
        
        start_time = time.time()
        best_model_path = os.path.join(save_dir, "best_model.pth")
        
        for epoch in range(self.start_epoch, num_epochs):
            logger.info(f'\nEpoch [{epoch + 1}/{num_epochs}]')
            
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            
            # 验证
            if val_loader:
                val_loss, val_acc = self.validate(val_loader)
            else:
                val_loss, val_acc = 0, 0
            
            # 更新学习率
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_acc if val_loader else train_acc)
            else:
                self.scheduler.step()
            
            # 记录历史
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            self.learning_rates.append(self.optimizer.param_groups[0]['lr'])
            
            # 打印结果
            logger.info(f'训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%')
            if val_loader:
                logger.info(f'验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%')
            logger.info(f'学习率: {self.optimizer.param_groups[0]["lr"]:.6f}')
            
            # 保存最佳模型
            current_acc = val_acc if val_loader else train_acc
            if current_acc > self.best_val_acc:
                self.best_val_acc = current_acc
                self.save_model(best_model_path, epoch, current_acc)
                logger.info(f'保存最佳模型，准确率: {current_acc:.2f}%')
            
            # 定期保存检查点
            if (epoch + 1) % self.config.get('save_freq', 10) == 0:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch+1}.pth")
                self.save_model(checkpoint_path, epoch, current_acc)
        
        training_time = time.time() - start_time
        logger.info(f"\n训练完成！总用时: {training_time / 3600:.2f} 小时")
        logger.info(f"最佳准确率: {self.best_val_acc:.2f}%")
        
        # 保存训练历史
        self.save_training_history(save_dir)
        
        return best_model_path
    
    def save_model(self, model_path: str, epoch: int, accuracy: float):
        """保存模型"""
        # 确保目录存在
        model_dir = os.path.dirname(model_path)
        os.makedirs(model_dir, exist_ok=True)
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'accuracy': accuracy,
            'config': self.config,
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }, model_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        if not os.path.exists(checkpoint_path):
            logger.warning(f"检查点文件不存在: {checkpoint_path}")
            return
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.start_epoch = checkpoint.get('epoch', 0) + 1
        self.best_val_acc = checkpoint.get('accuracy', 0)
        self.train_losses = checkpoint.get('train_losses', [])
        self.train_accuracies = checkpoint.get('train_accuracies', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
        
        logger.info(f"加载检查点成功，从epoch {self.start_epoch} 开始")
    
    def save_training_history(self, save_dir: str):
        """保存训练历史图表"""
        if not self.train_losses:
            return
        
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # 损失曲线
        axes[0, 0].plot(epochs, self.train_losses, 'b-', label='训练损失')
        if self.val_losses and any(self.val_losses):
            axes[0, 0].plot(epochs, self.val_losses, 'r-', label='验证损失')
        axes[0, 0].set_title('训练和验证损失')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('损失')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # 准确率曲线
        axes[0, 1].plot(epochs, self.train_accuracies, 'b-', label='训练准确率')
        if self.val_accuracies and any(self.val_accuracies):
            axes[0, 1].plot(epochs, self.val_accuracies, 'r-', label='验证准确率')
        axes[0, 1].set_title('训练和验证准确率')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('准确率 (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # 学习率曲线
        if self.learning_rates:
            axes[1, 0].plot(epochs, self.learning_rates, 'g-')
            axes[1, 0].set_title('学习率变化')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('学习率')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True)
        
        # 训练统计
        axes[1, 1].text(0.1, 0.8, f'最佳准确率: {self.best_val_acc:.2f}%', transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.7, f'总训练轮数: {len(self.train_losses)}', transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.6, f'最终训练准确率: {self.train_accuracies[-1]:.2f}%', transform=axes[1, 1].transAxes)
        if self.val_accuracies and self.val_accuracies[-1]:
            axes[1, 1].text(0.1, 0.5, f'最终验证准确率: {self.val_accuracies[-1]:.2f}%', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('训练统计')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        # 保存图片
        history_path = os.path.join(save_dir, 'training_history.png')
        plt.savefig(history_path, dpi=300, bbox_inches='tight')
        logger.info(f"训练历史图表已保存: {history_path}")
        
        plt.close()
    
    def evaluate_model(self, test_loader: DataLoader, model_path: str) -> Dict[str, Any]:
        """
        评估模型
        
        Args:
            test_loader: 测试数据加载器
            model_path: 模型文件路径
            
        Returns:
            Dict: 评估结果
        """
        logger.info("正在评估模型...")
        
        # 加载最佳模型
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.model.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # 计算准确率
        accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
        
        # 分类报告
        class_names = self.config.get('classes', [])
        report = classification_report(
            all_labels, all_preds, 
            target_names=class_names,
            output_dict=True
        )
        
        logger.info("分类报告:")
        logger.info(classification_report(all_labels, all_preds, target_names=class_names))
        
        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        
        # 保存混淆矩阵图
        save_dir = os.path.dirname(model_path)
        self._plot_confusion_matrix(cm, class_names, save_dir)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': all_preds,
            'true_labels': all_labels,
            'probabilities': all_probs
        }
    
    def _plot_confusion_matrix(self, cm: np.ndarray, class_names: List[str], save_dir: str):
        """绘制混淆矩阵"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('混淆矩阵')
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        
        cm_path = os.path.join(save_dir, 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        logger.info(f"混淆矩阵已保存: {cm_path}")
        plt.close()