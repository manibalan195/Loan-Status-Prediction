import numpy as np
from collections import Counter

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        
    @property
    def is_leaf(self):
        return self.value is not None

class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
    
    def fit(self, X, y):
        try:
            self.root = self._grow_tree(X, y)
        except Exception as e:
            print(f"Error growing tree: {e}")
            self.root = Node(value=0)  # Default to rejected
    
    def _grow_tree(self, X, y, depth=0):
        n_samples = X.shape[0] if len(X.shape) > 1 else 1
        n_labels = len(np.unique(y))
        
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            return Node(value=self._most_common_label(y))
        
        try:
            best_feat, best_thresh = self._best_split(X, y)
            left_idxs, right_idxs = self._split(X[:, best_feat], best_thresh)
            
            if len(left_idxs) == 0 or len(right_idxs) == 0:
                return Node(value=self._most_common_label(y))
                
            left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth+1)
            right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth+1)
            return Node(best_feat, best_thresh, left, right)
        except:
            return Node(value=self._most_common_label(y))
    
    def _most_common_label(self, y):
        if len(y) == 0:
            return 0
        counter = Counter(y)
        return counter.most_common(1)[0][0]
    
    def _best_split(self, X, y):
        best_gain = -1
        best_feat, best_thresh = None, None
        
        for feat_idx in range(X.shape[1]):
            thresholds = np.unique(X[:, feat_idx])
            for threshold in thresholds:
                gain = self._information_gain(y, X[:, feat_idx], threshold)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat_idx
                    best_thresh = threshold
        
        return best_feat, best_thresh
    
    def _information_gain(self, y, X_feature, threshold):
        parent_entropy = self._entropy(y)
        left_idxs, right_idxs = self._split(X_feature, threshold)
        
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0
        
        n = len(y)
        n_l, n_r = len(left_idxs), len(right_idxs)
        e_l, e_r = self._entropy(y[left_idxs]), self._entropy(y[right_idxs])
        return parent_entropy - (n_l/n * e_l + n_r/n * e_r)
    
    def _entropy(self, y):
        hist = np.bincount(y)
        ps = hist / np.sum(hist)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])
    
    def _split(self, X_column, threshold):
        left_idxs = np.where(X_column <= threshold)[0]
        right_idxs = np.where(X_column > threshold)[0]
        return left_idxs, right_idxs
    
    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])
    
    def _traverse_tree(self, x, node):
        if node.is_leaf:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)