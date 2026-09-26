import math
from typing import Optional
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from model import FullAttention, AttentionLayer, VariableWiseMultiScaleBlock, STATIC_TOKEN_DROPOUT_P, STATIC_RESIDUAL_DROPOUT_P, _validate_config, _validate_inputs

class GranularityW2PFM(nn.Module):
    task = 'granularity'
    simple_ffn_multiplier = 4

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
        self.power_points_per_hour = int(configs.power_points_per_hour)
        if self.power_points_per_hour not in {1, 4, 6}:
            raise ValueError('power_points_per_hour must be one of 1/4/6.')
        self.power_patch_len = self.patch_len * self.power_points_per_hour
        prediction_len_hours = configs.prediction_len
        self.pred_len = int(prediction_len_hours[-1])
        backbone_prediction_len_hours = int(configs.backbone_prediction_len_hours)
        if backbone_prediction_len_hours < self.pred_len:
            raise ValueError('backbone_prediction_len_hours must be greater than or equal to the requested prediction horizon.')
        self.backbone_prediction_len_hours = backbone_prediction_len_hours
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
        self.power_patch_projection = nn.Conv1d(dim_conv_input, self.d_model, kernel_size=self.power_patch_len, stride=self.power_patch_len)
        self.his_climate_patch_projection = nn.Conv1d(dim_conv_input, self.d_model, kernel_size=self.patch_len, stride=self.patch_len)
        self.nwp_patch_projection = nn.Conv1d(dim_conv_input, self.d_model, kernel_size=self.patch_len, stride=self.patch_len)
        hist_len_for_q = int(configs.history_len[-1])
        self.hist_query_len = hist_len_for_q
        self.future_query_len = self.backbone_prediction_len_hours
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
        self.pre_layer = nn.Linear(self.d_model, self.power_patch_len)

    def _pad_len_to_patch(self, x: Tensor) -> Tensor:
        t = x.shape[-1]
        pad = (self.patch_len - t % self.patch_len) % self.patch_len
        if pad == 0:
            return x
        return F.pad(x, (0, pad), mode='constant', value=0.0)

    def _pad_len_to_power_patch(self, x: Tensor) -> Tensor:
        t = x.shape[-1]
        pad = (self.power_patch_len - t % self.power_patch_len) % self.power_patch_len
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

    def _pad_weather_to_backbone_horizon(self, weather: Tensor) -> Tensor:
        if weather.shape[1] > self.future_query_len:
            raise ValueError(f'Future weather length {weather.shape[1]} exceeds backbone horizon {self.future_query_len}.')
        if weather.shape[1] == self.future_query_len:
            return weather
        pad_len = self.future_query_len - weather.shape[1]
        return F.pad(weather, (0, 0, 0, pad_len), mode='constant', value=0.0)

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
        if self.power_points_per_hour == 1:
            return self._forward_hourly(inputs, padding_mask)
        return self._forward_high_frequency(inputs, padding_mask)

    def _forward_hourly(self, inputs, padding_mask: Tensor):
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

    def _forward_high_frequency(self, inputs, padding_mask: Tensor):
        hist_power = inputs[0]
        era5_all = inputs[1]
        gfs_data = inputs[2]
        ec_data = inputs[3]
        zhongketianji_data = inputs[4]
        nwp_valid_mask = inputs[5]
        station_static_features = inputs[6]
        image_features = inputs[7]
        alphaearth_features = inputs[8]
        bsz = hist_power.shape[0]
        hist_len_hours = int(self.hist_query_len)
        pred_len_hours = int(self.pred_len)
        hist_power_points = hist_len_hours * self.power_points_per_hour
        pred_power_points = pred_len_hours * self.power_points_per_hour
        full_power_points = hist_power_points + pred_power_points
        if hist_power.shape[1] != hist_power_points:
            raise ValueError(f'High-frequency history length mismatch: got {hist_power.shape[1]}, expected {hist_power_points}.')
        if era5_all.shape[1] < hist_len_hours + pred_len_hours:
            raise ValueError(f'Hourly ERA5 length mismatch: got {era5_all.shape[1]}, expected at least {hist_len_hours + pred_len_hours}.')
        if padding_mask.shape[1] < full_power_points:
            raise ValueError(f'High-frequency padding length mismatch: got {padding_mask.shape[1]}, expected at least {full_power_points}.')
        hist_climate = era5_all[:, :hist_len_hours, :].to(device=hist_power.device, dtype=hist_power.dtype)
        n_v = 1 + hist_climate.shape[-1]
        backbone_gfs_data = self._pad_weather_to_backbone_horizon(gfs_data)
        backbone_ec_data = self._pad_weather_to_backbone_horizon(ec_data)
        backbone_zhongketianji_data = self._pad_weather_to_backbone_horizon(zhongketianji_data)
        nwp_data = self._fuse_weather_sources(gfs_data=backbone_gfs_data, ec_data=backbone_ec_data, zhongketianji_data=backbone_zhongketianji_data, valid_mask=nwp_valid_mask)
        power_full_mask = padding_mask[:, :full_power_points].to(dtype=hist_power.dtype, device=hist_power.device)
        power_hist_mask = power_full_mask[:, :hist_power_points]
        power_future_mask = power_full_mask[:, hist_power_points:]
        hourly_hist_mask = power_hist_mask.reshape(bsz, hist_len_hours, self.power_points_per_hour).amax(dim=-1)
        hourly_future_mask = power_future_mask.reshape(bsz, pred_len_hours, self.power_points_per_hour).amax(dim=-1)
        hourly_full_mask = torch.cat([hourly_hist_mask, hourly_future_mask], dim=1)
        hist_climate = hist_climate * hourly_hist_mask.unsqueeze(-1)
        power_class_mask = power_full_mask.unsqueeze(-1).clone()
        power_pred_valid = power_full_mask > 0
        power_pred_valid[:, :hist_power_points] = False
        power_class_mask[:, :, 0][power_pred_valid] = 3.0
        climate_class_mask = hourly_full_mask.unsqueeze(-1).repeat(1, 1, n_v - 1)
        climate_pred_valid = hourly_full_mask > 0
        climate_pred_valid[:, :hist_len_hours] = False
        climate_class_mask[climate_pred_valid.unsqueeze(-1).expand_as(climate_class_mask)] = 2.0
        power_time_mask = self._build_time_mask(bsz, hist_power_points, pred_power_points, power_full_mask, 1, hist_power.dtype)
        climate_time_mask = self._build_time_mask(bsz, hist_len_hours, pred_len_hours, hourly_full_mask, n_v - 1, hist_power.dtype)
        power_hist = hist_power[:, :, 0] * power_hist_mask
        full_power_series = self._build_future_power_series(power_hist, power_full_mask, pred_power_points)
        if nwp_data.shape[1] != self.future_query_len:
            raise ValueError(f'Fused future weather length mismatch: got {nwp_data.shape[1]}, expected {self.future_query_len}.')
        hist_climate_series = hist_climate
        future_climate_series = nwp_data[:, :pred_len_hours]
        power_feats = [full_power_series]
        if self.use_time_mask:
            power_feats.append(power_time_mask)
        if self.use_class_mask:
            power_feats.append(power_class_mask)
        power_in = torch.cat(power_feats, dim=-1).permute(0, 2, 1)
        power_in = self._pad_len_to_power_patch(power_in)
        power_patch = self.power_patch_projection(power_in).permute(0, 2, 1)
        his_feats = [hist_climate_series.unsqueeze(-1)]
        if self.use_time_mask:
            his_feats.append(climate_time_mask[:, :hist_len_hours].unsqueeze(-1))
        if self.use_class_mask:
            his_feats.append(climate_class_mask[:, :hist_len_hours].unsqueeze(-1))
        his_4d = torch.cat(his_feats, dim=-1)
        his_patch = self._embed_patches(his_4d, self.his_climate_patch_projection)
        nwp_feats = [future_climate_series.unsqueeze(-1)]
        if self.use_time_mask:
            nwp_feats.append(climate_time_mask[:, hist_len_hours:].unsqueeze(-1))
        if self.use_class_mask:
            nwp_feats.append(climate_class_mask[:, hist_len_hours:].unsqueeze(-1))
        nwp_4d = torch.cat(nwp_feats, dim=-1)
        nwp_patch = self._embed_patches(nwp_4d, self.nwp_patch_projection)
        climate_patch = torch.cat([his_patch, nwp_patch], dim=1)
        nt = min(power_patch.shape[1], climate_patch.shape[1])
        power_patch = power_patch[:, :nt]
        climate_patch = climate_patch[:, :nt]
        x_tokens = torch.cat([power_patch.unsqueeze(2), climate_patch], dim=2)
        patch_mask = self._prepare_patch_mask(hourly_full_mask, nt)
        hist_patch_count = int(math.ceil(float(hist_len_hours) / float(self.patch_len)))
        if hist_patch_count <= 0 or hist_patch_count > nt:
            raise ValueError(f'Invalid historical patch count: hist_patch_count={hist_patch_count}, Nt={nt}.')
        pred_patch = int(math.ceil(float(pred_len_hours) / float(self.patch_len)))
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
        prediction = prediction[:, :pred_power_points]
        return (prediction, attns)
