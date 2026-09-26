import math
from typing import Optional, Tuple
import torch
from torch import nn, Tensor
import torch.nn.functional as F
STATIC_TOKEN_DROPOUT_P = 0.25
STATIC_RESIDUAL_DROPOUT_P = 0.1

class FullAttention(nn.Module):

    def __init__(self, mask_flag: bool=True, scale: Optional[float]=None, attention_dropout: float=0.1, output_attention: bool=False):
        super().__init__()
        self.mask_flag = mask_flag
        self.scale = scale
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries: Tensor, keys: Tensor, values: Tensor, attn_mask: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
        _, _, _, e_dim = queries.shape
        scale = self.scale if self.scale is not None else 1.0 / math.sqrt(float(e_dim))
        scores = torch.einsum('blhe,bshe->bhls', queries, keys)
        if self.mask_flag and attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + attn_mask
        attn = torch.softmax(scores * scale, dim=-1)
        attn = self.dropout(attn)
        out = torch.einsum('bhls,bshd->blhd', attn, values)
        if self.output_attention:
            return (out.contiguous(), attn)
        return (out.contiguous(), None)

class AttentionLayer(nn.Module):

    def __init__(self, attention: FullAttention, d_model: int, n_heads: int, d_keys: Optional[int]=None, d_values: Optional[int]=None, is_gated: int=0):
        super().__init__()
        self.is_gated = bool(is_gated)
        self.n_heads = n_heads
        d_keys = d_keys or d_model // n_heads
        d_values = d_values or d_model // n_heads
        q_out_dim = d_keys * n_heads * (2 if self.is_gated else 1)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, q_out_dim)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)

    def forward(self, queries: Tensor, keys: Tensor, values: Tensor, attn_mask: Optional[Tensor], q_padding_mask: Optional[Tensor]=None):
        bsz, l_q, _ = queries.shape
        _, l_k, _ = keys.shape
        h = self.n_heads
        q_proj = self.query_projection(queries)
        if self.is_gated:
            q_proj = q_proj.reshape(bsz, l_q, h, -1)
            q_head, gate_score = torch.split(q_proj, q_proj.shape[-1] // 2, dim=-1)
        else:
            q_head = q_proj.reshape(bsz, l_q, h, -1)
            gate_score = None
        k_head = self.key_projection(keys).reshape(bsz, l_k, h, -1)
        v_head = self.value_projection(values).reshape(bsz, l_k, h, -1)
        out, attn = self.inner_attention(q_head, k_head, v_head, attn_mask)
        if gate_score is not None:
            out = out * torch.sigmoid(gate_score)
        out = out.reshape(bsz, l_q, -1)
        if q_padding_mask is not None:
            out = out * q_padding_mask.unsqueeze(-1).to(out.dtype)
        out = self.out_projection(out)
        return (out, attn)

class MultiScaleFFN(nn.Module):

    def __init__(self, d_model: int, num_vars: int, dropout: float=0.1, fusion_mode: str='concat_linear', ffn_branch_mask: str='110110'):
        super().__init__()
        if fusion_mode != 'concat_linear' or ffn_branch_mask != '110110':
            raise ValueError('MSFFN requires concat_linear and the fixed paper mask 110110.')
        self.var_embedding = nn.Embedding(num_vars, d_model)
        self.branch_k1 = nn.Conv1d(d_model, d_model, kernel_size=1, padding=0)
        self.branch_k3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.fusion_linear = nn.Linear(d_model * 4, d_model)
        self.activation = nn.GELU()
        self.branch_sparse5_t2_self = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
        self.branch_sparse7_t3_self = nn.Conv1d(d_model, d_model, kernel_size=3, padding=3, dilation=3)
        self.active_branches = [('k1', self.branch_k1), ('k3', self.branch_k3), ('sparse5_t2_self', self.branch_sparse5_t2_self), ('sparse7_t3_self', self.branch_sparse7_t3_self)]

    @staticmethod
    def _reshape_branch(out: Tensor, bsz: int, n_v: int, d_model: int, n_t: int) -> Tensor:
        return out.reshape(bsz, n_v, d_model, n_t).permute(0, 3, 1, 2)

    def forward(self, x: Tensor) -> Tensor:
        bsz, n_t, n_v, d_model = x.shape
        var_ids = torch.arange(n_v, device=x.device).unsqueeze(0).unsqueeze(0).expand(bsz, n_t, n_v)
        var_emb = self.var_embedding(var_ids)
        x = x + var_emb
        x_conv = x.permute(0, 2, 3, 1).reshape(bsz * n_v, d_model, n_t)
        branch_outputs = [self._reshape_branch(module(x_conv), bsz, n_v, d_model, n_t) for _, module in self.active_branches]
        out_cat = torch.cat(branch_outputs, dim=-1)
        out = self.fusion_linear(out_cat)
        out = self.activation(out)
        return out

class VariableWiseMultiScaleBlock(nn.Module):

    def __init__(self, d_model: int, n_heads: int, num_vars: int, dropout: float=0.1, ffn_fusion_mode: str='concat_linear', is_gated: int=1, time_branch_enable: int=1, feature_branch_enable: int=1, use_variable_aware_ffn: int=1, ffn_branch_mask: str='110110', simple_ffn_multiplier=4):
        super().__init__()
        self.time_branch_enable = bool(time_branch_enable)
        self.feature_branch_enable = bool(feature_branch_enable)
        self.use_variable_aware_ffn = bool(use_variable_aware_ffn)
        if self.time_branch_enable:
            self.time_attention = AttentionLayer(FullAttention(mask_flag=True, attention_dropout=dropout, output_attention=True), d_model=d_model, n_heads=n_heads, is_gated=is_gated)
        self.feature_attention = AttentionLayer(FullAttention(mask_flag=False, attention_dropout=dropout, output_attention=True), d_model=d_model, n_heads=n_heads, is_gated=is_gated)
        if self.use_variable_aware_ffn:
            self.ffn = MultiScaleFFN(d_model=d_model, num_vars=num_vars, dropout=dropout, fusion_mode=ffn_fusion_mode, ffn_branch_mask=ffn_branch_mask)
        if not self.use_variable_aware_ffn:
            self.simple_ffn = nn.Sequential(nn.Linear(d_model, d_model * simple_ffn_multiplier), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * simple_ffn_multiplier, d_model), nn.Dropout(dropout))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, padding_mask: Tensor):
        bsz, n_t, n_v, d_model = x.shape
        if self.time_branch_enable:
            x_time = x.permute(0, 2, 1, 3).reshape(bsz * n_v, n_t, d_model)
            pad_time = padding_mask.unsqueeze(1).repeat(1, n_v, 1).reshape(bsz * n_v, n_t)
            time_mask = (pad_time == 0).unsqueeze(1).unsqueeze(2)
            time_out, time_attn = self.time_attention(x_time, x_time, x_time, time_mask, pad_time)
            time_out = time_out.reshape(bsz, n_v, n_t, d_model).permute(0, 2, 1, 3)
        else:
            time_out = torch.zeros_like(x)
            time_attn = None
        if self.feature_branch_enable:
            x_feat = x.reshape(bsz * n_t, n_v, d_model)
            feat_out, feat_attn = self.feature_attention(x_feat, x_feat, x_feat, None, None)
            feat_out = feat_out.reshape(bsz, n_t, n_v, d_model)
        else:
            feat_out = torch.zeros_like(x)
            feat_attn = None
        h = x + self.dropout(time_out) + self.dropout(feat_out)
        h = self.norm1(h)
        if self.use_variable_aware_ffn:
            ffn_out = self.ffn(h)
        else:
            ffn_out = self.simple_ffn(h)
        y = self.norm2(h + self.dropout(ffn_out))
        attn_info = {'time_attn': time_attn, 'feature_attn': feat_attn}
        return (y, attn_info)

class W2PFM(nn.Module):
    task = 'point'
    simple_ffn_multiplier = 4
    power_points_per_hour = 1

    def __init__(self, configs, input_len: int=72, fea_number: int=7):
        super().__init__()
        _validate_config(configs)
        if fea_number != 7:
            raise ValueError('The model requires power and exactly six weather variables.')
        self.num_vars = int(fea_number)
        self.raw_num_vars = self.num_vars
        self.history_relation_token_enable = bool(int(configs.history_relation_token_enable))
        self.encoder_num_vars = self.raw_num_vars + int(self.history_relation_token_enable)
        self.patch_len = int(configs.patch_len)
        self.pred_len = int(configs.prediction_len[-1])
        self.d_model = int(configs.d_model)
        self.n_heads = int(configs.n_heads)
        self.num_layers = int(configs.num_layers)
        self.dropout = float(configs.dropout)
        self.use_time_mask = bool(int(configs.time_mask))
        self.use_class_mask = bool(int(configs.class_mask))
        self.time_branch_enable = bool(int(configs.time_branch_enable))
        self.feature_branch_enable = bool(int(configs.feature_branch_enable))
        self.weather_fusion_mode = str(configs.weather_fusion_mode)
        self.static_fusion_mode = str(configs.static_fusion_mode)
        self.image_class_embed_dim = int(configs.image_class_embed_dim)
        if self.image_class_embed_dim <= 0:
            raise ValueError('image_class_embed_dim must be a positive integer.')
        self.static_fusion_scale = float(configs.static_fusion_scale)
        self.static_fusion_layers = int(configs.static_fusion_layers)
        self.use_satellite_features = bool(int(configs.use_satellite_features))
        self.use_alphaearth_features = bool(int(configs.use_alphaearth_features))
        self.use_station_static_features = bool(int(configs.use_station_static_features))
        self.station_static_dim = int(configs.station_static_dim)
        self.georsclip_num_classes = int(configs.georsclip_num_classes)
        self.alphaearth_feature_dim = int(configs.alphaearth_feature_dim)
        self.memory_decay_rate = nn.Parameter(torch.tensor(float(configs.memory_decay_rate_init)))
        self.ffn_fusion_mode = str(configs.ffn_fusion_mode)
        self.ffn_branch_mask = str(configs.ffn_branch_mask)
        dim_conv_input = 1 + int(self.use_time_mask) + int(self.use_class_mask)
        self.power_patch_projection = nn.Conv1d(dim_conv_input, self.d_model, kernel_size=self.patch_len, stride=self.patch_len)
        self.his_climate_patch_projection = nn.Conv1d(dim_conv_input, self.d_model, kernel_size=self.patch_len, stride=self.patch_len)
        self.nwp_patch_projection = nn.Conv1d(dim_conv_input, self.d_model, kernel_size=self.patch_len, stride=self.patch_len)
        hist_len_for_q = int(configs.history_len[-1])
        self.hist_query_len = hist_len_for_q
        self.future_query_len = self.pred_len
        self.num_climate_query_vars = self.num_vars - 1
        if self.use_satellite_features:
            self.compact_image_class_embedding = nn.Embedding(self.georsclip_num_classes, self.image_class_embed_dim)
        self.alphaearth_feature_projection = nn.Linear(self.alphaearth_feature_dim, self.d_model)
        self.alphaearth_token_norm = nn.LayerNorm(self.d_model)
        self.station_static_token_projection = nn.Linear(self.station_static_dim, self.d_model)
        self.station_static_token_norm = nn.LayerNorm(self.d_model)
        self.image_cross_attn = AttentionLayer(FullAttention(mask_flag=False, attention_dropout=self.dropout, output_attention=True), d_model=self.d_model, n_heads=self.n_heads, is_gated=0)
        self.image_cross_norm = nn.LayerNorm(self.d_model)
        self.static_rezero_alpha = nn.Parameter(torch.zeros(1))
        self.static_gate_query = nn.Parameter(torch.zeros(self.d_model))
        self.static_gate_norm = nn.LayerNorm(self.d_model)
        static_gate_hidden_dim = max(16, self.d_model // 4)
        self.static_gate_mlp = nn.Sequential(nn.Linear(self.d_model * 2, static_gate_hidden_dim), nn.GELU(), nn.Linear(static_gate_hidden_dim, 1), nn.Sigmoid())
        self.static_residual_dropout = nn.Dropout(STATIC_RESIDUAL_DROPOUT_P)
        satellite_grid_level = int(configs.satellite_grid_level)
        self.num_satellite_tiles = (2 * satellite_grid_level - 1) ** 2
        self.compact_image_projection = nn.Linear(self.num_satellite_tiles * self.image_class_embed_dim, self.d_model)
        self.compact_image_token_norm = nn.LayerNorm(self.d_model)
        self.weather_var_queries = nn.Parameter(torch.randn(self.num_climate_query_vars, self.d_model))
        self.weather_future_value_projection = nn.Linear(self.future_query_len, self.d_model)
        if self.history_relation_token_enable:
            self.history_relation_patch_mlp = nn.Sequential(nn.Linear(self.raw_num_vars * self.d_model, self.d_model * 2), nn.GELU(), nn.Dropout(self.dropout), nn.Linear(self.d_model * 2, self.d_model), nn.LayerNorm(self.d_model))
            self.history_relation_query = nn.Parameter(torch.randn(1, self.d_model) * 0.02)
            self.history_relation_pool_attn = AttentionLayer(FullAttention(mask_flag=True, attention_dropout=self.dropout, output_attention=True), d_model=self.d_model, n_heads=self.n_heads, is_gated=0)
        self.encoder = nn.ModuleList([VariableWiseMultiScaleBlock(d_model=self.d_model, n_heads=self.n_heads, num_vars=self.encoder_num_vars, dropout=self.dropout, ffn_fusion_mode=self.ffn_fusion_mode, is_gated=int(configs.attn_is_gated), time_branch_enable=int(self.time_branch_enable), feature_branch_enable=int(self.feature_branch_enable), use_variable_aware_ffn=int(configs.use_variable_aware_ffn), ffn_branch_mask=self.ffn_branch_mask, simple_ffn_multiplier=int(self.simple_ffn_multiplier)) for _ in range(self.num_layers)])
        self.pre_layer = nn.Linear(self.d_model, self.patch_len)

    def _pad_len_to_patch(self, x: Tensor) -> Tensor:
        t = x.shape[-1]
        pad = (self.patch_len - t % self.patch_len) % self.patch_len
        if pad == 0:
            return x
        return F.pad(x, (0, pad), mode='constant', value=0.0)

    def _build_time_mask(self, bsz: int, hist_len: int, pred_len: int, full_mask: Tensor, num_vars: int, dtype: torch.dtype):
        left = torch.arange(-hist_len, 0, device=full_mask.device, dtype=dtype)
        right = torch.arange(1, pred_len + 1, device=full_mask.device, dtype=dtype)
        base = torch.cat([left, right], dim=0) / float(hist_len + pred_len)
        base = base.unsqueeze(0).repeat(bsz, 1)
        masked = base * full_mask
        return masked.unsqueeze(-1).repeat(1, 1, num_vars)

    def _fuse_weather_sources(self, gfs_data, ec_data, zhongketianji_data, valid_mask):
        sources = torch.stack([gfs_data, ec_data, zhongketianji_data], dim=1)
        valid_mask = valid_mask.to(device=sources.device, dtype=sources.dtype)
        valid = valid_mask[:, :, None, None]
        if self.weather_fusion_mode == 'valid_mean':
            denom = valid.sum(dim=1).clamp_min(1.0)
            return (sources * valid).sum(dim=1) / denom
        weights = self._meteorouter_weights(sources, valid_mask)
        return (sources * weights[:, :, None, :]).sum(dim=1)

    def _meteorouter_weights(self, sources: Tensor, valid_mask: Tensor) -> Tensor:
        if sources.shape[3] != self.num_climate_query_vars:
            raise ValueError(f'Weather variable count mismatch: got {sources.shape[3]}, expected {self.num_climate_query_vars}.')
        if sources.shape[2] != self.future_query_len:
            raise ValueError(f'Future weather sequence length mismatch: got {sources.shape[2]}, expected {self.future_query_len}.')
        values = self.weather_future_value_projection(sources.permute(0, 1, 3, 2))
        query = self.weather_var_queries.to(device=sources.device, dtype=sources.dtype)
        query = query.view(1, 1, self.num_climate_query_vars, self.d_model)
        scores = (values * query).sum(dim=-1) / math.sqrt(float(self.d_model))
        valid = valid_mask[:, :, None].to(device=sources.device, dtype=sources.dtype)
        masked_scores = scores.masked_fill(valid <= 0, -1000000000.0)
        weights = torch.softmax(masked_scores, dim=1) * valid
        weight_sum = weights.sum(dim=1, keepdim=True)
        return torch.where(weight_sum > 0, weights / weight_sum.clamp_min(1e-06), torch.zeros_like(weights))

    def _embed_patches(self, data_4d: Tensor, conv: nn.Conv1d) -> Tensor:
        bsz, t_len, n_c, f_dim = data_4d.shape
        x = data_4d.permute(0, 2, 3, 1).reshape(bsz * n_c, f_dim, t_len)
        x = self._pad_len_to_patch(x)
        x = conv(x)
        x = x.reshape(bsz, n_c, self.d_model, x.shape[-1]).permute(0, 3, 1, 2)
        return x

    def _prepare_patch_mask(self, full_mask: Tensor, nt: int) -> Tensor:
        need_len = nt * self.patch_len
        mask = full_mask[:, :need_len]
        mask = mask.reshape(mask.shape[0], nt, self.patch_len)
        return mask.max(dim=-1).values

    def _prepare_georsclip_class_tokens(self, class_ids: Tensor) -> Tensor:
        class_ids = class_ids.to(dtype=torch.long)
        if class_ids.shape[1] != self.num_satellite_tiles:
            raise ValueError(f'compact_flatten expects {self.num_satellite_tiles} GeoRSCLIP class ids, got {class_ids.shape[1]}.')
        class_emb = self.compact_image_class_embedding(class_ids)
        flat_emb = class_emb.reshape(class_emb.shape[0], self.num_satellite_tiles * self.image_class_embed_dim)
        image_token = self.compact_image_projection(flat_emb).unsqueeze(1)
        return self.compact_image_token_norm(image_token)

    def _prepare_alphaearth_tokens(self, alphaearth_features: Tensor) -> Tensor:
        alphaearth_tokens = self.alphaearth_feature_projection(alphaearth_features)
        return self.alphaearth_token_norm(alphaearth_tokens)

    def _prepare_station_static_tokens(self, station_static_features: Tensor) -> Tensor:
        static_tokens = self.station_static_token_projection(station_static_features).unsqueeze(1)
        return self.station_static_token_norm(static_tokens)

    def _get_effective_static_fusion_layers(self) -> int:
        if self.static_fusion_layers < 0:
            return self.num_layers
        return min(self.static_fusion_layers, self.num_layers)

    def _get_static_layer_scale(self, layer_idx: int):
        effective_layers = self._get_effective_static_fusion_layers()
        if self.static_fusion_scale <= 0.0 or effective_layers <= 0 or layer_idx >= effective_layers:
            return None
        decay_rate = F.softplus(self.memory_decay_rate)
        lam = torch.exp(-decay_rate * float(layer_idx))
        return self.static_fusion_scale * lam

    def _apply_static_token_dropout(self, static_tokens: Tensor) -> Tensor:
        if not self.training or STATIC_TOKEN_DROPOUT_P <= 0.0:
            return static_tokens
        keep_mask = torch.rand(static_tokens.shape[0], 1, 1, device=static_tokens.device, dtype=static_tokens.dtype) >= STATIC_TOKEN_DROPOUT_P
        return static_tokens * keep_mask

    def _inject_static_context(self, x_tokens: Tensor, static_tokens: Tensor, layer_idx: int):
        layer_scale = self._get_static_layer_scale(layer_idx)
        if layer_scale is None:
            return (x_tokens, None, None)
        bsz, n_t, n_v, d_model = x_tokens.shape
        flat_tokens = x_tokens.reshape(bsz, n_t * n_v, d_model)
        cross_out, cross_attn = self.image_cross_attn(flat_tokens, static_tokens, static_tokens, None, None)
        cross_summary = self.static_gate_norm(cross_out).mean(dim=1)
        gate_query = self.static_gate_query.unsqueeze(0).expand(bsz, -1)
        gate_input = torch.cat([cross_summary, gate_query], dim=-1)
        sample_gate = self.static_gate_mlp(gate_input)
        gated_cross_out = sample_gate[:, None, :] * cross_out
        gated_cross_out = self.static_residual_dropout(gated_cross_out)
        static_candidate = self.image_cross_norm(flat_tokens + layer_scale * gated_cross_out)
        flat_tokens = flat_tokens + self.static_rezero_alpha * (static_candidate - flat_tokens)
        return (flat_tokens.reshape(bsz, n_t, n_v, d_model), cross_attn, sample_gate)

    def _tokenize_site_features(self, image_features: Optional[Tensor], alphaearth_features: Optional[Tensor], station_static_features: Tensor) -> Optional[Tensor]:
        if self.static_fusion_mode == 'none':
            return None
        static_token_parts = []
        if self.use_satellite_features and image_features is not None:
            static_token_parts.append(self._prepare_georsclip_class_tokens(image_features))
        if self.use_alphaearth_features and alphaearth_features is not None:
            static_token_parts.append(self._prepare_alphaearth_tokens(alphaearth_features))
        if self.use_station_static_features:
            static_token_parts.append(self._prepare_station_static_tokens(station_static_features))
        return torch.cat(static_token_parts, dim=1) if static_token_parts else None

    def _build_future_power_series(self, power_hist, full_mask, pred_len):
        future_power = power_hist.new_zeros((power_hist.shape[0], pred_len, 1))
        future_power = future_power * full_mask[:, -pred_len:].unsqueeze(-1)
        return torch.cat([power_hist.unsqueeze(-1), future_power], dim=1)

    def _build_mpe_token(self, x_tokens: Tensor, patch_mask: Tensor, hist_patch_count: int):
        if not self.history_relation_token_enable:
            raise RuntimeError('History relation token construction is disabled by configuration.')
        if x_tokens.shape[2] != self.raw_num_vars:
            raise ValueError(f'History relation token must be built before relation variable is appended: got {x_tokens.shape[2]} vars, expected {self.raw_num_vars}.')
        if hist_patch_count <= 0 or hist_patch_count > x_tokens.shape[1]:
            raise ValueError(f'Invalid hist_patch_count={hist_patch_count} for Nt={x_tokens.shape[1]}.')
        if patch_mask.shape[1] < hist_patch_count:
            raise ValueError(f'patch_mask has {patch_mask.shape[1]} patches, cannot cover {hist_patch_count} historical patches.')
        hist_patch_mask = patch_mask[:, :hist_patch_count]
        valid_hist = hist_patch_mask > 0
        if not bool(valid_hist.any(dim=1).all().item()):
            raise ValueError('Each sample must have at least one valid historical patch for relation pooling.')
        bsz, _, _, d_model = x_tokens.shape
        hist_tokens = x_tokens[:, :hist_patch_count, :self.raw_num_vars, :]
        hist_flat = hist_tokens.reshape(bsz, hist_patch_count, self.raw_num_vars * d_model)
        local_relation_tokens = self.history_relation_patch_mlp(hist_flat)
        query = self.history_relation_query.to(device=x_tokens.device, dtype=x_tokens.dtype)
        query = query.unsqueeze(0).expand(bsz, 1, d_model)
        relation_attn_mask = (~valid_hist).unsqueeze(1).unsqueeze(2)
        relation_token, relation_attn = self.history_relation_pool_attn(query, local_relation_tokens, local_relation_tokens, relation_attn_mask, None)
        return (relation_token[:, 0, :], relation_attn)

    def _append_mpe_token(self, x_tokens: Tensor, patch_mask: Tensor, hist_patch_count: int):
        relation_token, relation_attn = self._build_mpe_token(x_tokens, patch_mask, hist_patch_count)
        relation_tokens = relation_token[:, None, None, :].expand(x_tokens.shape[0], x_tokens.shape[1], 1, x_tokens.shape[3])
        return (torch.cat([x_tokens, relation_tokens], dim=2), relation_attn)

    def forward(self, inputs, padding_mask: Tensor):
        _validate_inputs(self, inputs, padding_mask)
        hist_power = inputs[0]
        era5_all = inputs[1]
        gfs_data = inputs[2]
        ec_data = inputs[3]
        zhongketianji_data = inputs[4]
        nwp_valid_mask = inputs[5]
        station_static_features = inputs[6]
        image_features = inputs[7]
        alphaearth_features = inputs[8]
        hist_len = hist_power.shape[1]
        hist_climate = era5_all[:, :hist_len, :].to(device=hist_power.device, dtype=hist_power.dtype)
        x_hist = torch.cat([hist_power, hist_climate], dim=-1)
        bsz, hist_len, n_v = x_hist.shape
        pred_len = self.pred_len
        full_len = hist_len + pred_len
        nwp_data = self._fuse_weather_sources(gfs_data=gfs_data, ec_data=ec_data, zhongketianji_data=zhongketianji_data, valid_mask=nwp_valid_mask)
        full_mask = padding_mask[:, :full_len].to(dtype=x_hist.dtype, device=x_hist.device)
        hist_mask = full_mask[:, :hist_len]
        x_hist = x_hist * hist_mask.unsqueeze(-1)
        class_mask = full_mask.unsqueeze(-1).repeat(1, 1, n_v)
        pred_region = torch.zeros_like(full_mask, dtype=torch.bool)
        pred_region[:, -pred_len:] = True
        pred_valid = (full_mask > 0) & pred_region
        class_mask[:, :, 0][pred_valid] = 3.0
        class_mask[:, :, 1:][pred_valid.unsqueeze(-1).expand(-1, -1, n_v - 1)] = 2.0
        time_mask = self._build_time_mask(bsz, hist_len, pred_len, full_mask, n_v, x_hist.dtype)
        power_hist = x_hist[:, :, 0]
        full_power_series = self._build_future_power_series(power_hist, full_mask, pred_len)
        hist_climate_series = x_hist[:, :, 1:]
        power_feats = [full_power_series]
        if self.use_time_mask:
            power_feats.append(time_mask[:, :, 0:1])
        if self.use_class_mask:
            power_feats.append(class_mask[:, :, 0:1])
        power_in = torch.cat(power_feats, dim=-1)
        power_in = power_in.permute(0, 2, 1)
        power_in = self._pad_len_to_patch(power_in)
        power_patch = self.power_patch_projection(power_in).permute(0, 2, 1)
        his_cli = hist_climate_series
        his_feats = [his_cli.unsqueeze(-1)]
        if self.use_time_mask:
            his_feats.append(time_mask[:, :hist_len, 1:].unsqueeze(-1))
        if self.use_class_mask:
            his_feats.append(class_mask[:, :hist_len, 1:].unsqueeze(-1))
        his_4d = torch.cat(his_feats, dim=-1)
        his_patch = self._embed_patches(his_4d, self.his_climate_patch_projection)
        nwp_feats = [nwp_data.unsqueeze(-1)]
        if self.use_time_mask:
            nwp_feats.append(time_mask[:, hist_len:, 1:].unsqueeze(-1))
        if self.use_class_mask:
            nwp_feats.append(class_mask[:, hist_len:, 1:].unsqueeze(-1))
        nwp_4d = torch.cat(nwp_feats, dim=-1)
        nwp_patch = self._embed_patches(nwp_4d, self.nwp_patch_projection)
        climate_patch = torch.cat([his_patch, nwp_patch], dim=1)
        nt = min(power_patch.shape[1], climate_patch.shape[1])
        power_patch = power_patch[:, :nt, :]
        climate_patch = climate_patch[:, :nt, :, :]
        x_tokens = torch.cat([power_patch.unsqueeze(2), climate_patch], dim=2)
        patch_mask = self._prepare_patch_mask(full_mask, nt)
        hist_patch_count = None
        if self.history_relation_token_enable:
            hist_patch_count = int(math.ceil(float(hist_len) / float(self.patch_len)))
            if hist_patch_count <= 0 or hist_patch_count > nt:
                raise ValueError(f'Invalid historical patch count: hist_patch_count={hist_patch_count}, Nt={nt}.')
        pred_patch = int(math.ceil(float(pred_len) / float(self.patch_len)))
        static_tokens = self._tokenize_site_features(image_features=image_features, alphaearth_features=alphaearth_features, station_static_features=station_static_features)
        if self.static_fusion_mode == 'cross_attn' and static_tokens is not None:
            static_tokens = self._apply_static_token_dropout(static_tokens)
        attns = []
        relation_token_appended = not self.history_relation_token_enable
        for layer_idx, layer in enumerate(self.encoder):
            static_cross_attn = None
            static_gate = None
            history_relation_attn = None
            if self.static_fusion_mode == 'cross_attn' and static_tokens is not None:
                x_tokens, static_cross_attn, static_gate = self._inject_static_context(x_tokens, static_tokens, layer_idx)
            if self.history_relation_token_enable and (not relation_token_appended):
                x_tokens, history_relation_attn = self._append_mpe_token(x_tokens, patch_mask, hist_patch_count)
                relation_token_appended = True
            x_tokens, layer_attn = layer(x_tokens, patch_mask)
            if history_relation_attn is not None:
                layer_attn['history_relation_attn'] = history_relation_attn.detach()
            if static_cross_attn is not None:
                layer_attn['static_cross_attn'] = static_cross_attn
            if static_gate is not None:
                layer_attn['static_gate'] = static_gate.detach()
                layer_attn['static_rezero_alpha'] = self.static_rezero_alpha.detach()
            attns.append(layer_attn)
        pred_tokens = x_tokens[:, -pred_patch:, 0, :]
        prediction = self.pre_layer(pred_tokens).reshape(bsz, -1)
        prediction = prediction[:, :pred_len]
        return (prediction, attns)
import copy
from collections.abc import Mapping
from types import SimpleNamespace as ModelConfig

def _validate_config(config):
    if str(config.ffn_fusion_mode) != 'concat_linear' or str(config.ffn_branch_mask) != '110110':
        raise ValueError('MSFFN configuration is fixed to concat_linear and 110110.')
    if str(config.weather_fusion_mode) not in {'var_token_query', 'valid_mean'}:
        raise ValueError('weather_fusion_mode must be var_token_query or valid_mean.')
    if str(config.static_fusion_mode) not in {'none', 'cross_attn'}:
        raise ValueError('static_fusion_mode must be none or cross_attn.')
    if int(config.sim_branch_enable) != 0:
        raise ValueError('The non-paper sim attention branch is not supported.')
    if str(config.image_token_mode) != 'compact_flatten' or str(config.vision_backbone) != 'GeoRSCLIP_3':
        raise ValueError('The package consumes compact GeoRSCLIP_3 class IDs.')
    if int(config.georsclip_num_classes) != 5:
        raise ValueError('The saved model requires the original five-class mapping.')
    if str(config.future_power_fill_mode) != 'zero':
        raise ValueError('Future power inputs must be zero-filled.')
    if int(config.non_norm) != 1 or int(config.use_time_mask) != 0:
        raise ValueError('Use the frozen external normalization and six weather variables.')
    if int(config.d_model) % int(config.n_heads) != 0:
        raise ValueError('d_model must be divisible by n_heads.')
    if len(config.history_len) != len(config.prediction_len) or not config.history_len:
        raise ValueError('History and prediction configurations must be nonempty and paired.')
    if int(config.history_len[-1]) <= 0 or int(config.prediction_len[-1]) <= 0:
        raise ValueError('History and prediction horizons must be positive.')

def _validate_inputs(model, inputs, padding_mask):
    if len(inputs) != 9:
        raise ValueError('Expected exactly nine inputs in the documented order.')
    r = model.power_points_per_hour
    h = model.hist_query_len
    p = model.pred_len
    b = inputs[0].shape[0]
    dtype = model.power_patch_projection.weight.dtype
    device = model.power_patch_projection.weight.device
    expected = [(b, h * r, 1), (b, h + p, 6), (b, p, 6), (b, p, 6), (b, p, 6), (b, 3)]
    for index, shape in enumerate(expected):
        value = inputs[index]
        if not isinstance(value, Tensor) or tuple(value.shape) != shape:
            raise ValueError('Input %d must have shape %s.' % (index, shape))
        if value.dtype != dtype or value.device != device or (not bool(torch.isfinite(value).all())):
            raise ValueError('Inputs must be finite tensors with the model dtype and device.')
    if not bool(((inputs[5] == 0) | (inputs[5] == 1)).all()):
        raise ValueError('NWP availability must contain only zero or one.')
    if not isinstance(padding_mask, Tensor) or tuple(padding_mask.shape) != (b, (h + p) * r):
        raise ValueError('padding_mask has the wrong shape.')
    if padding_mask.device != device or not bool(((padding_mask == 0) | (padding_mask == 1)).all()):
        raise ValueError('padding_mask must be a binary tensor on the model device.')
    if not bool((padding_mask[:, :h * r].sum(dim=1) > 0).all()):
        raise ValueError('Every sample requires valid historical power.')
    if not bool((padding_mask[:, h * r:].sum(dim=1) > 0).all()):
        raise ValueError('Every sample requires a valid prediction horizon.')
    flags = [model.use_station_static_features, model.use_satellite_features, model.use_alphaearth_features]
    shapes = [(b, model.station_static_dim), (b, model.num_satellite_tiles), (b, 1, model.alphaearth_feature_dim)]
    for index, flag, shape in zip((6, 7, 8), flags, shapes):
        if not flag:
            continue
        value = inputs[index]
        if not isinstance(value, Tensor) or tuple(value.shape) != shape or value.device != device:
            raise ValueError('Enabled static input %d must have shape %s on the model device.' % (index, shape))
        if index == 7:
            if value.dtype != torch.int64 or not bool(((value >= 0) & (value < 5)).all()):
                raise ValueError('GeoRSCLIP input must contain int64 class IDs in [0, 4].')
        elif value.dtype != dtype or not bool(torch.isfinite(value).all()):
            raise ValueError('Enabled static features must be finite and use the model dtype.')

def build_model(config, task='point'):
    if isinstance(config, Mapping):
        config = ModelConfig(**dict(config))
    else:
        config = copy.copy(config)
    if task == 'point':
        cls = W2PFM
    elif task == 'quantile':
        from quantile_model import QuantileW2PFM
        cls = QuantileW2PFM
    elif task == 'granularity':
        from granularity_model import GranularityW2PFM
        cls = GranularityW2PFM
    else:
        raise ValueError('task must be point, quantile, or granularity.')
    if len(config.climate_features) != 6:
        raise ValueError('The model requires exactly six ordered weather variables.')
    return cls(config, input_len=config.history_len[-1], fea_number=7)

def load_checkpoint(model, path, adaptation=None):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, Mapping) or not all((isinstance(k, str) and isinstance(v, Tensor) for k, v in state.items())):
        raise ValueError('Expected a plain tensor state_dict.')
    target = model.state_dict()
    if set(state) != set(target):
        raise ValueError('Checkpoint keys differ: missing=%s unexpected=%s' % (sorted(set(target) - set(state)), sorted(set(state) - set(target))))
    excluded = set()
    expected_source = {}
    if adaptation == 'quantile':
        if model.task != 'quantile':
            raise ValueError('Quantile adaptation requires a quantile model.')
        excluded = {'pre_layer.weight', 'pre_layer.bias'}
        expected_source = {'pre_layer.weight': (model.patch_len, model.d_model), 'pre_layer.bias': (model.patch_len,)}
    elif adaptation == 'granularity':
        if model.task != 'granularity' or model.power_points_per_hour not in (4, 6):
            raise ValueError('Granularity adaptation requires a 10- or 15-minute model.')
        excluded = {'power_patch_projection.weight', 'power_patch_projection.bias', 'pre_layer.weight', 'pre_layer.bias'}
        expected_source = {'power_patch_projection.weight': (model.d_model, model.power_patch_projection.in_channels, model.patch_len), 'power_patch_projection.bias': (model.d_model,), 'pre_layer.weight': (model.patch_len, model.d_model), 'pre_layer.bias': (model.patch_len,)}
    elif adaptation is not None:
        raise ValueError('adaptation must be None, quantile, or granularity.')
    for key, value in state.items():
        if value.dtype != target[key].dtype:
            raise ValueError('Checkpoint dtype mismatch at ' + key)
        shape = expected_source[key] if key in excluded else tuple(target[key].shape)
        if tuple(value.shape) != tuple(shape):
            raise ValueError('Checkpoint shape mismatch at %s: expected %s, got %s.' % (key, shape, tuple(value.shape)))
        if not bool(torch.isfinite(value).all()):
            raise ValueError('Nonfinite checkpoint tensor at ' + key)
    assembled = {key: target[key] if key in excluded else value for key, value in state.items()}
    model.load_state_dict(assembled, strict=True)
    loaded = model.state_dict()
    for key in set(state) - excluded:
        if not torch.equal(loaded[key].cpu(), state[key]):
            raise RuntimeError('Checkpoint tensor changed during loading: ' + key)
    return {'loaded_keys': sorted(set(state) - excluded), 'initialized_keys': sorted(excluded)}
