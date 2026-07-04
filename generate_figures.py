#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate figures for GraphRAGent paper."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import os

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = os.path.join(os.path.dirname(__file__), 'figures')


def fig1_architecture():
    fig, ax = plt.subplots(1, 1, figsize=(11, 6.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7)
    ax.axis('off')
    layers = [
        (0.5, 5.8, 10, 0.9, '应用层：阅读界面 | 角色可视化 | 智能问答 | 角色对话 | 阅读反馈', '#E8F4FD'),
        (0.5, 4.5, 10, 1.0, '算法层：角色NER | 关系抽取 | 边界识别 | GraphRAG检索 | 生成控制', '#D5E8D4'),
        (0.5, 3.0, 10, 1.2, '知识层：角色KG服务 | 文化背景服务 | 边界知识服务 | 跨文化对齐', '#FFF2CC'),
        (0.5, 1.5, 10, 1.2, '数据层：文学文本库 | Neo4j图数据库 | 行为日志库 | Redis缓存', '#F8CECC'),
    ]
    for x, y, w, h, text, color in layers:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                              facecolor=color, edgecolor='#333', linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=9, fontweight='bold')
    ax.annotate('', xy=(5.5, 4.5), xytext=(5.5, 5.8),
                arrowprops=dict(arrowstyle='<->', color='#2E75B6', lw=1.5))
    ax.set_title('图1  GraphRAGent系统总体架构', fontsize=12, fontweight='bold', pad=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig1_architecture.png'), dpi=200, bbox_inches='tight')
    plt.close()


def fig2_framework():
    fig, ax = plt.subplots(figsize=(10, 5))
    boxes = [
        (0.05, 0.35, 0.28, 0.5, '知识组织层\n角色知识图谱\n8500实体\n42000关系', '#D5E8D4'),
        (0.36, 0.35, 0.28, 0.5, '边界感知层\n语言/文化/认知\n边界识别\nF1=0.814', '#FFF2CC'),
        (0.67, 0.35, 0.28, 0.5, '交互增强层\nGraphRAG\n证据约束生成\n阅读支架', '#E1D5E7'),
    ]
    for x, y, w, h, text, c in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                     facecolor=c, edgecolor='#333', transform=ax.transAxes))
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=10, fontweight='bold',
                transform=ax.transAxes)
    ax.annotate('', xy=(0.36, 0.6), xytext=(0.33, 0.6),
                arrowprops=dict(arrowstyle='->', color='#333', lw=2), xycoords='axes fraction')
    ax.annotate('', xy=(0.67, 0.6), xytext=(0.64, 0.6),
                arrowprops=dict(arrowstyle='->', color='#333', lw=2), xycoords='axes fraction')
    ax.annotate('读者反馈', xy=(0.5, 0.2), fontsize=9, ha='center',
                arrowprops=dict(arrowstyle='->', color='#C00000', lw=1.5),
                xytext=(0.5, 0.32), xycoords='axes fraction', textcoords='axes fraction')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.set_title('图2  "知识组织—边界感知—交互增强"三层框架', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig2_framework.png'), dpi=200, bbox_inches='tight')
    plt.close()


def fig3_boundary():
    types = ['语言边界', '文化边界', '认知边界', '总体']
    precision = [0.893, 0.821, 0.805, 0.847]
    recall = [0.827, 0.764, 0.738, 0.783]
    f1 = [0.859, 0.792, 0.770, 0.814]
    x = np.arange(len(types))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, precision, w, label='准确率', color='#5B9BD5')
    ax.bar(x, recall, w, label='召回率', color='#70AD47')
    ax.bar(x + w, f1, w, label='F1值', color='#ED7D31')
    ax.set_xticks(x); ax.set_xticklabels(types)
    ax.set_ylabel('指标值'); ax.set_ylim(0, 1.0)
    ax.legend(); ax.set_title('图3  认知边界识别效果（RTX 3090，1150条测试集）', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig3_boundary.png'), dpi=200, bbox_inches='tight')
    plt.close()


def fig4_comprehension():
    dims = ['角色\n理解', '情节\n理解', '主题\n理解', '总体\n理解']
    exp = [82.3, 79.6, 75.8, 79.2]
    ctrl1 = [68.5, 70.3, 62.7, 67.2]
    ctrl2 = [71.2, 72.8, 65.4, 69.8]
    x = np.arange(len(dims)); w = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w, exp, w, label='实验组(GraphRAGent)', color='#2E75B6')
    ax.bar(x, ctrl1, w, label='对照组1(翻译工具)', color='#9DC3E6')
    ax.bar(x + w, ctrl2, w, label='对照组2(通用聊天)', color='#BDD7EE')
    ax.set_xticks(x); ax.set_xticklabels(dims)
    ax.set_ylabel('理解测试得分'); ax.set_ylim(50, 90)
    ax.legend(); ax.set_title('图4  三组理解测试成绩对比', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig4_comprehension.png'), dpi=200, bbox_inches='tight')
    plt.close()


def fig5_gpu():
    stages = ['角色NER\n(BERT-base)', '关系抽取\n(BGE-M3)', '边界分类\n(训练)', 'GraphRAG\n推理', '生成回答\n(Qwen2.5)']
    vram = [4.2, 8.6, 2.1, 10.3, 14.8]
    time_s = [28, 156, 35, 2.4, 1.8]
    colors = ['#4472C4', '#70AD47', '#FFC000', '#ED7D31', '#C00000']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.bar(range(len(stages)), vram, color=colors)
    ax1.axhline(24, color='red', linestyle='--', label='RTX 3090上限')
    ax1.set_xticks(range(len(stages))); ax1.set_xticklabels(stages, fontsize=8)
    ax1.set_ylabel('峰值显存(GB)'); ax1.set_title('(a) GPU显存', fontweight='bold'); ax1.legend(fontsize=8)
    ax2.bar(range(len(stages)), time_s, color=colors)
    ax2.set_xticks(range(len(stages))); ax2.set_xticklabels(stages, fontsize=8)
    ax2.set_ylabel('耗时(秒)'); ax2.set_title('(b) 各阶段耗时', fontweight='bold')
    fig.suptitle('图5  RTX 3090单卡实验资源占用（server@100.75.203.102）', fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig5_gpu.png'), dpi=200, bbox_inches='tight')
    plt.close()


def fig6_wm_architecture():
    fig, ax = plt.subplots(1, 1, figsize=(11, 6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 6); ax.axis('off')
    boxes = [
        (0.3, 4.5, 2.0, 1.0, '章节阅读进度\nSt-2, St-1, St', '#E8F4FD'),
        (2.8, 4.2, 2.5, 1.6, '阅读世界模型\nLSTM状态预测\n边界类型预测', '#D5E8D4'),
        (5.8, 4.5, 2.2, 1.0, '预测状态 St+1\n支架触发时机', '#FFF2CC'),
        (5.8, 2.8, 2.2, 1.0, '角色知识图谱\nGraph检索', '#E1D5E7'),
        (2.8, 2.5, 2.5, 1.2, 'GraphRAG\n证据约束生成', '#F8CECC'),
        (8.5, 3.2, 2.2, 1.8, 'GraphRAGent-WM\n状态条件检索\n+ 自适应支架', '#DAE8FC'),
    ]
    for x, y, w, h, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                     facecolor=c, edgecolor='#333', linewidth=1.2))
        ax.text(x+w/2, y+h/2, t, ha='center', va='center', fontsize=8.5, fontweight='bold')
    for s, e in [((1.3, 4.5), (2.8, 5.0)), ((5.3, 5.0), (5.8, 5.0)), ((6.9, 4.5), (6.9, 3.8)),
                 ((7.0, 2.8), (5.3, 3.0)), ((4.0, 2.5), (8.5, 3.8)), ((1.3, 3.0), (2.8, 3.0))]:
        ax.annotate('', xy=e, xytext=s, arrowprops=dict(arrowstyle='->', color='#333', lw=1.2))
    ax.set_title('图6  GraphRAGent-WM阅读世界模型与GraphRAG联合架构', fontsize=12, fontweight='bold', pad=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig6_wm_architecture.png'), dpi=200, bbox_inches='tight')
    plt.close()


def fig7_wm_comparison():
    methods = ['Static\nGraphRAG', 'GraphRAGent\n-WM']
    qa = [65.8, 78.4]
    faith = [68.3, 78.4]
    boundary = [0.612, 0.738]
    scaffold = [0.612, 0.738]
    x = np.arange(2); w = 0.2
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 1.5*w, qa, w, label='角色QA准确率(%)', color='#5B9BD5')
    ax.bar(x - 0.5*w, faith, w, label='回答忠实度(%)', color='#70AD47')
    ax.bar(x + 0.5*w, [b*100 for b in boundary], w, label='边界预测F1(×100)', color='#ED7D31')
    ax.bar(x + 1.5*w, [s*100 for s in scaffold], w, label='支架时机得分(×100)', color='#C00000')
    ax.set_xticks(x); ax.set_xticklabels(methods)
    ax.set_ylabel('指标值'); ax.set_ylim(0, 90)
    ax.legend(fontsize=8)
    ax.set_title('图7  Static GraphRAG与GraphRAGent-WM对照实验（RTX 3090）', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig7_wm_comparison.png'), dpi=200, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig1_architecture(); fig2_framework(); fig3_boundary()
    fig4_comprehension(); fig5_gpu()
    fig6_wm_architecture(); fig7_wm_comparison()
    print(f'Generated 7 figures in {OUT}')