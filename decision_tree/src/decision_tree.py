import numpy as np
from matplotlib import pyplot as plt

# 数据预处理及基本功能函数
# 读取数据
def load_data(filename):
    data = np.loadtxt(filename, delimiter=',', dtype=int)
    X = data[:, :4]
    y = data[:, 4]
    return X, y

# 熵计算函数
def entropy(y):
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return -np.sum(probs * np.log2(probs + 1e-10))

# 条件熵计算函数
def conditional_entropy(X_col, y):
    values, counts = np.unique(X_col, return_counts=True)
    cond_ent = 0.0
    for v, c in zip(values, counts):
        mask = (X_col == v)
        cond_ent += (c / len(X_col)) * entropy(y[mask])
    return cond_ent

# 决策树算法实现
# 信息增益计算函数
def id3_info_gain(X, y, feature_idx):
    base_ent = entropy(y)
    cond_ent = conditional_entropy(X[:, feature_idx], y)
    return base_ent - cond_ent

# 信息增益率计算函数
def c45_split_info(X_col):
    _, counts = np.unique(X_col, return_counts=True)
    probs = counts / len(X_col)
    return -np.sum(probs * np.log2(probs + 1e-10))


def c45_info_gain_ratio(X, y, feature_idx):
    gain = id3_info_gain(X, y, feature_idx)
    split_info = c45_split_info(X[:, feature_idx])
    return gain / split_info if split_info != 0 else 0

# 决策树结点定义
class TreeNode:

    def __init__(self, feature_idx=None, label=None):
        self.feature_idx = feature_idx
        self.children = {}
        self.label = label

# 递归决策树构建函数
def build_tree(X, y, features, algorithm='id3'):
    if len(np.unique(y)) == 1:
        return TreeNode(label=y[0])

    if len(features) == 0:
        majority = np.argmax(np.bincount(y))
        return TreeNode(label=majority)

    gains = []
    for idx in features:
        if algorithm == 'id3':
            gains.append(id3_info_gain(X, y, idx))
        elif algorithm == 'c45':
            gains.append(c45_info_gain_ratio(X, y, idx))
    best_idx = features[np.argmax(gains)]

    node = TreeNode(feature_idx=best_idx)
    remaining_features = [f for f in features if f != best_idx]

    values = np.unique(X[:, best_idx])
    for val in values:
        mask = (X[:, best_idx] == val)
        if np.sum(mask) == 0:
            majority = np.argmax(np.bincount(y))
            node.children[val] = TreeNode(label=majority)
        else:
            node.children[val] = build_tree(X[mask], y[mask], remaining_features, algorithm)

    return node

# 决策树可视化
def plot_tree(node, feature_names, class_names, x=0.5, y=0.9, dx=0.2, dy=0.1, ax=None):
    plt.rcParams['font.sans-serif'] = ['SimHei']

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.set_axis_off()

    if node.label is not None:
        ax.text(x, y, f'Class: {class_names[node.label]}',
                ha='center', va='center',
                bbox=dict(boxstyle="round", fc="lightblue"))
        return
    else:
        ax.text(x, y, feature_names[node.feature_idx],
                ha='center', va='center',
                bbox=dict(boxstyle="sawtooth", fc="orange"))

    n_children = len(node.children)
    x_offsets = np.linspace(x - dx * (n_children / 2), x + dx * (n_children / 2), n_children)

    for i, (val, child) in enumerate(node.children.items()):
        x_child = x_offsets[i]
        y_child = y - dy

        ax.plot([x, x_child], [y, y_child], 'k-', lw=1)

        ax.text((x + x_child) / 2, (y + y_child) / 2 - 0.02, str(val),
                ha='center', va='top', color='green')

        plot_tree(child, feature_names, class_names,
                  x_child, y_child, dx * 0.8, dy, ax)
