import time
import numpy as np
import pandas as pd
from .retriever import Retriever

class RAGPipeline:
    def __init__(self, config, model_pipeline, active_covariates, use_hint=False, variable_weights=None):
        """
        Build the RAG pipeline wrapper around the forecasting model.

        Args:
            config: Runtime configuration.
            model_pipeline: Forecasting model interface with `predict_df`.
            active_covariates: Covariate columns used in retrieval and prediction.
            use_hint: Whether to append future target hints.
            variable_weights: Optional global variable-weight dictionary.
        """
        self.config = config
        self.pipeline = model_pipeline
        self.active_covariates = active_covariates 
        self.use_hint = use_hint 
        
        self.retriever = Retriever(config, variable_weights=variable_weights)
    
    def _get_window_sizes(self):
        mw = self.config['model_window']
        return {
            'left': mw.get('left_padding', 0),
            'core': mw.get('core_window', 0),
            'right': mw.get('right_padding', 0),
            'total': mw.get('total_size', sum([mw.get('left_padding', 0), mw.get('core_window', 0), mw.get('right_padding', 0)]))
        }

    def _add_target_hint(self, df):
        target_col = self.config['feature_mapping']['target']
        mw = self.config['model_window']
        hint_start = mw['left_padding'] + mw['core_window'] 
        hints = np.zeros(len(df))
        if target_col in df.columns:
            hints[hint_start:] = df[target_col].values[hint_start:]
        return hints

    def prepare_rag_input(self, query_df, context_list, do_alignment=False):
        dummy_start = pd.Timestamp("2020-01-01")
        offset = 0
        dfs = []
        target_col = self.config['feature_mapping']['target']
        keep_cols = list(set([target_col] + self.active_covariates))
        keep_cols = [c for c in keep_cols if c in query_df.columns or c == target_col]
        final_cols = [c for c in keep_cols if c != target_col]
        if self.use_hint: final_cols.append('target_hint')

        ws = self._get_window_sizes()
        
        for ctx in context_list[::-1]: 
            df = ctx['df'].copy()
            if do_alignment:
                df = self._align_context_values(query_df, df)
            df['time'] = [dummy_start + pd.Timedelta(seconds=t+offset) for t in range(len(df))]
            df['id'] = "rag_seq"
            if self.use_hint: df['target_hint'] = self._add_target_hint(df)
            exist_cols = [c for c in keep_cols + (['target_hint'] if self.use_hint else []) if c in df.columns]
            dfs.append(df[exist_cols + ['time', 'id']])
            offset += len(df)
        
        h_len = ws['left']
        q_hist = query_df.iloc[:h_len].copy() if h_len > 0 else pd.DataFrame(columns=query_df.columns)
        
        if len(q_hist) > 0:
            q_hist['time'] = [dummy_start + pd.Timedelta(seconds=t+offset) for t in range(len(q_hist))]
            q_hist['id'] = "rag_seq"
            if self.use_hint: q_hist['target_hint'] = 0.0
            exist_cols = [c for c in keep_cols + (['target_hint'] if self.use_hint else []) if c in q_hist.columns]
            dfs.append(q_hist[exist_cols + ['time', 'id']])
        
        input_df = pd.concat(dfs) if dfs else pd.DataFrame()
        
        fut_len = ws['core'] + ws['right']
        
        if len(query_df) > h_len:
            q_fut = query_df.iloc[h_len:h_len+fut_len].copy()
        else:
            q_fut = pd.DataFrame(index=range(fut_len))
            for c in final_cols:
                q_fut[c] = np.nan
                
        q_fut['time'] = [dummy_start + pd.Timedelta(seconds=t+offset+h_len) for t in range(fut_len)]
        q_fut['id'] = "rag_seq"
        
        if self.use_hint: 
            hints = self._add_target_hint(query_df)
            q_fut['target_hint'] = hints[h_len:h_len+fut_len] if len(hints) > h_len else 0.0
            
        exist_fut_cols = [c for c in final_cols + ['time', 'id'] if c in q_fut.columns]
        q_fut = q_fut[exist_fut_cols]
        
        for df_obj in [input_df, q_fut]:
            if not df_obj.empty:
                for c in df_obj.columns:
                    if c not in ['time', 'id']:
                        df_obj[c] = df_obj[c].astype("float32")
            
        return input_df, q_fut
    
    def _align_context_values(self, query_df, ctx_df):
        target = self.config['feature_mapping']['target']
        if target not in query_df or target not in ctx_df: return ctx_df
        
        q_mean = query_df[target].mean()
        c_mean = ctx_df[target].mean()
        delta = q_mean - c_mean
        
        aligned = ctx_df.copy()
        num_cols = aligned.select_dtypes(include=[np.number]).columns
        for c in num_cols:
             aligned[c] = aligned[c] + delta
        return aligned

    def _evaluate_single_shot(self, query_case, context_subset, do_alignment=False):
        input_df, future_df = self.prepare_rag_input(query_case, context_subset, do_alignment=do_alignment)
        pred_len = self.config['model_window']['total_size'] - self.config['model_window']['left_padding']
        try:
            fc = self.pipeline.predict_df(
                input_df, future_df=future_df, prediction_length=pred_len,
                id_column="id", timestamp_column="time", target=self.config['feature_mapping']['target']
            )
            h_len = self.config['model_window']['left_padding']
            c_len = self.config['model_window']['core_window']
            y_true = query_case[self.config['feature_mapping']['target']].iloc[h_len:h_len+c_len].values
            y_pred = fc['0.5'].values[:c_len]
            return float(np.mean((y_true - y_pred)**2))
        except:
            return float('inf')

    def optimize_k_and_predict(self, query_case, kb_data_std, max_k=12, strategy='weighted_euclidean', do_alignment=False):
        t0 = time.time()
        retrieved_items = self.retriever.retrieve(query_case, kb_data_std, k=max_k, strategy=strategy)
        
        start_k = 3
        if len(retrieved_items) < start_k + 1:
            return {"k": 0, "mse": None, "mae": None, "avg_time": time.time() - t0}
        
        proxy_query = retrieved_items[0]['df'] 
        candidate_pool = retrieved_items[1:]   
        
        best_k_idx = start_k
        current_ctx = candidate_pool[:start_k]
        best_mse = self._evaluate_single_shot(proxy_query, current_ctx, do_alignment=do_alignment)
        
        for k_idx in range(start_k + 1, min(len(candidate_pool), max_k) + 1):
            next_ctx = candidate_pool[:k_idx]
            curr_mse = self._evaluate_single_shot(proxy_query, next_ctx, do_alignment=do_alignment)
            if curr_mse < best_mse:
                best_mse = curr_mse
                best_k_idx = k_idx
        
        final_context = retrieved_items[:best_k_idx]
        input_df, future_df = self.prepare_rag_input(query_case, final_context, do_alignment=do_alignment)
        ws = self._get_window_sizes()
        pred_len = ws['core'] + ws['right']
        
        try:
            fc = self.pipeline.predict_df(
                input_df, future_df=future_df, prediction_length=pred_len,
                id_column="id", timestamp_column="time", target=self.config['feature_mapping']['target']
            )
            h_len = ws['left']
            c_len = ws['core']
            y_pred = fc['0.5'].values[:c_len]
            full_pred = fc['0.5'].values
            
            target_col = self.config['feature_mapping']['target']
            if target_col in query_case.columns and len(query_case) >= h_len + c_len:
                y_true = query_case[target_col].iloc[h_len:h_len+c_len].values
                diff = y_true - y_pred
                mse, mae = float(np.mean(diff**2)), float(np.mean(np.abs(diff)))
            else:
                mse, mae = None, None
            t1 = time.time()
            return {
                "k": best_k_idx,
                "mse": mse,
                "mae": mae,
                "pred": full_pred,
                "avg_time": t1 - t0 
            }
        except:
            t1 = time.time()
            return {"k": best_k_idx, "mse": None, "mae": None, "pred": None,"avg_time": t1 - t0}

    def predict_with_fixed_k(self, query_case, kb_data_std, k=5, strategy='weighted_euclidean', do_alignment=False):
        t0 = time.time()
        retrieved_items = self.retriever.retrieve(query_case, kb_data_std, k=k, strategy=strategy)
        
        if k > 0 and len(retrieved_items) < 1:
             return {"k": k, "mse": None, "mae": None, "avg_time": time.time() - t0}

        input_df, future_df = self.prepare_rag_input(query_case, retrieved_items, do_alignment=do_alignment)

        ws = self._get_window_sizes()
        pred_len = ws['core'] + ws['right']
        
        try:
            fc = self.pipeline.predict_df(
                input_df, future_df=future_df, prediction_length=pred_len,
                id_column="id", timestamp_column="time", target=self.config['feature_mapping']['target']
            )
            h_len = ws['left']
            c_len = ws['core']
            y_pred = fc['0.5'].values[:c_len]
            full_pred = fc['0.5'].values
            
            target_col = self.config['feature_mapping']['target']
            if target_col in query_case.columns and len(query_case) >= h_len + c_len:
                y_true = query_case[target_col].iloc[h_len:h_len+c_len].values
                diff = y_true - y_pred
                mse, mae = float(np.mean(diff**2)), float(np.mean(np.abs(diff)))
            else:
                mse, mae = None, None
                
            t1 = time.time()
            return {
                "k": k,
                "mse": mse,
                "mae": mae,
                "pred": full_pred,
                "avg_time": t1 - t0
            }
        except:
            t1 = time.time()
            return {"k": k, "mse": None, "mae": None, "pred": None, "avg_time": t1 - t0}
