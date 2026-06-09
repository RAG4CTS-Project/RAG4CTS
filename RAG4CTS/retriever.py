import numpy as np
import pandas as pd
import random
from scipy.spatial.distance import cosine, euclidean

try:
    from fastdtw import fastdtw
    HAS_DTW = True
except ImportError:
    HAS_DTW = False

class Retriever:
    def __init__(self, config, use_decay=True, variable_weights=None):
        """
        Args:
            config: Configuration dictionary.
            use_decay:
                True  -> Use the temporal decay weights used by the proposed method.
                False -> Use uniform weights, except for zero target weight in the core window.
            variable_weights:
                Optional variable-weight dictionary such as {'n21': 0.8, 'p25': 0.5}.
                If None, all variables default to weight 1.0.
        """
        self.target = config['feature_mapping']['target']
        self.covs = config['feature_mapping']['covariates']
        self.mw = config['model_window']
        self.use_decay = use_decay
        
        self.var_weights_map = variable_weights if variable_weights is not None else {}
        
        self.w_target_temporal, self.w_cov_temporal = self._build_strict_weights()

    def _build_strict_weights(self):
        left = self.mw.get('left_padding', 0)
        core = self.mw.get('core_window', 0)
        right = self.mw.get('right_padding', 0)
        total = left + core + right
        
        w_cov = np.ones(total)
        w_target = np.zeros(total)

        if self.use_decay:
            # History
            if left > 0: 
                w_cov[:left] = np.linspace(0.5, 1.0, left)
                w_target[:left] = np.linspace(0.5, 1.0, left)
            # Core
            if core > 0:
                w_cov[left:left+core] = 1.0
                w_target[left:left+core] = 0.0
            # Future
            if right > 0: 
                w_cov[left+core:] = np.linspace(1.0, 0.5, right)
                w_target[left+core:] = np.linspace(1.0, 0.5, right)
        else:
            w_cov[:] = 1.0 
            w_target[:] = 1.0
            if core > 0:
                w_target[left:left+core] = 0.0
            
        return w_target, w_cov


    def _get_vec_and_weights(self, df):
        """
        Build the concatenated feature vector and its final weights
        (temporal weight multiplied by variable weight).
        """
        vec_parts = []
        weight_parts = []
        
        if self.target in df.columns:
            vec_parts.append(df[self.target].values.astype(np.float64))
            
            alpha_t = self.var_weights_map.get(self.target, 1.0)
            weight_parts.append(self.w_target_temporal * alpha_t)
            
        for c in self.covs:
            if c in df.columns:
                vec_parts.append(df[c].values.astype(np.float64))
                
                alpha_c = self.var_weights_map.get(c, 1.0)
                weight_parts.append(self.w_cov_temporal * alpha_c) 
                
        return np.concatenate(vec_parts), np.concatenate(weight_parts)

    def _z_normalize(self, vec, weights):
        mask = weights > 0
        if not np.any(mask): return vec
        valid_part = vec[mask]
        mu = np.mean(valid_part)
        sigma = np.std(valid_part)
        if sigma < 1e-9: sigma = 1.0
        new_vec = vec.copy()
        new_vec[mask] = (valid_part - mu) / sigma
        return new_vec

    def _calc_distance(self, q_vec, k_vec, w_vec, metric='euclidean', do_z_norm=False):
        if do_z_norm:
            q_proc = self._z_normalize(q_vec, w_vec)
            k_proc = self._z_normalize(k_vec, w_vec)
        else:
            q_proc = q_vec
            k_proc = k_vec

        if metric == 'euclidean':
            return euclidean(q_proc, k_proc, w=w_vec)
        elif metric == 'cosine':
            d = cosine(q_proc, k_proc, w=w_vec)
            return 1.0 if np.isnan(d) else d
        elif metric == 'dtw':
            if not HAS_DTW: return float('inf')
            mask = w_vec > 0
            if not np.any(mask): return 0.0
            d, _ = fastdtw(q_proc[mask], k_proc[mask], radius=1)
            return d
        return float('inf')

    @staticmethod
    def compute_variable_weights(kb_list, target_col, covariate_cols, sample_size=3000):
        """
        Compute global variable weights with mutual information instead of
        Pearson correlation so nonlinear dependencies can also be captured.
        """
        if not kb_list:
            return None
        
        try:
            from sklearn.feature_selection import mutual_info_regression
        except ImportError:
            print("Warning: sklearn not found. Falling back to a target-only weight map.")
            return {target_col: 1.0}
            
        import random
        selected = kb_list
        if len(kb_list) > sample_size:
            selected = random.sample(kb_list, sample_size)
            
        all_cols = [target_col] + covariate_cols
        data_frames = [item['df'][all_cols] for item in selected]
        full_df = pd.concat(data_frames, ignore_index=True)
        
        full_df = full_df.dropna()
        if len(full_df) > 10000:
            full_df = full_df.sample(10000, random_state=42)

        weights = {}
        weights[target_col] = 1.0
        
        print("      (Calculating weights using Mutual Information...)")
        
        mi_scores = {}
        max_mi = 0.0
        
        for cov in covariate_cols:
            if cov in full_df.columns:
                X = full_df[[cov]].values
                y = full_df[target_col].values
                
                mi = mutual_info_regression(X, y, discrete_features=False, random_state=42)[0]
                mi_scores[cov] = mi
                if mi > max_mi:
                    max_mi = mi
            else:
                mi_scores[cov] = 0.0

        if max_mi < 1e-6:
            max_mi = 1.0
        
        for cov in covariate_cols:
            raw_mi = mi_scores[cov]
            normalized_weight = 0.3 + 0.6 * (raw_mi / max_mi)
            
            weights[cov] = float(np.round(normalized_weight, 4))
            
        return weights

    def retrieve(self, query_df, kb_list, k=5, strategy='coarse_wcos_fine_weuc'):
        if not kb_list or k <= 0: return []
        
        q_vec, w_vec = self._get_vec_and_weights(query_df)
        COARSE_K = min(len(kb_list), 50) 
        candidates = []

        coarse_config = {
            'coarse_wcos_fine_wmp':  ('cosine', False),
            'coarse_wcos_fine_weuc': ('cosine', False),
            'coarse_wcos_fine_dtw':  ('cosine', False),
            'coarse_weuc_fine_wmp':  ('euclidean', False), 
            'coarse_weuc_fine_dtw':  ('euclidean', False),
            'coarse_wmp_fine_dtw':   ('euclidean', True),
        }

        if strategy in coarse_config:
            c_metric, c_znorm = coarse_config[strategy]
            coarse_scores = []
            for item in kb_list:
                kb_vec, _ = self._get_vec_and_weights(item['df'])
                try:
                    dist = self._calc_distance(q_vec, kb_vec, w_vec, metric=c_metric, do_z_norm=c_znorm)
                except: dist = float('inf')
                coarse_scores.append((item, dist))
            
            coarse_scores.sort(key=lambda x: x[1])
            candidates = [x[0] for x in coarse_scores[:COARSE_K]]
        else:
            candidates = kb_list

        final_scores = []
        for item in candidates:
            kb_vec, _ = self._get_vec_and_weights(item['df'])
            dist = float('inf')
            try:
                if strategy in ['ours', 'direct_wmp', 'coarse_wcos_fine_wmp', 'coarse_weuc_fine_wmp']:
                    dist = self._calc_distance(q_vec, kb_vec, w_vec, metric='euclidean', do_z_norm=True)
                elif strategy in ['coarse_wcos_fine_weuc', 'direct_weuc', 'unweighted_euclidean']:
                    dist = self._calc_distance(q_vec, kb_vec, w_vec, metric='euclidean', do_z_norm=False)
                elif strategy in ['coarse_wcos_fine_dtw', 'coarse_weuc_fine_dtw', 'coarse_wmp_fine_dtw']:
                    dist = self._calc_distance(q_vec, kb_vec, w_vec, metric='dtw', do_z_norm=False)
                elif strategy == 'direct_wcos':
                    dist = self._calc_distance(q_vec, kb_vec, w_vec, metric='cosine', do_z_norm=False)
            except: pass
            final_scores.append((item, dist))

        final_scores.sort(key=lambda x: x[1])
        return [x[0] for x in final_scores[:k]]
