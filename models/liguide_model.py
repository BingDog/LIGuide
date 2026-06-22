import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter, scatter_mean
from tqdm.auto import tqdm

# from models.common import compose_context, ShiftedSoftplus
from models.common import compose_context, ShiftedSoftplus, GaussianSmearing, MLP
from models.egnn import EGNN


def get_refine_net(refine_net_type, config):
    if refine_net_type == 'uni_o2':
        raise NotImplementedError(refine_net_type)
    elif refine_net_type == 'egnn':
        refine_net = EGNN(
            num_layers=config.num_layers,
            hidden_dim=config.hidden_dim,
            edge_feat_dim=config.edge_feat_dim,
            num_r_gaussian=config.num_r_gaussian,
            k=config.knn,
            cutoff=config.r_max,
            update_x=config.update_x
        )
    else:
        raise ValueError(refine_net_type)
    return refine_net


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (
                np.linspace(
                    beta_start ** 0.5,
                    beta_end ** 0.5,
                    num_diffusion_timesteps,
                    dtype=np.float64,
                )
                ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = (alphas_cumprod[1:] / alphas_cumprod[:-1])

    alphas = np.clip(alphas, a_min=0.001, a_max=1.)

    # Use sqrt of this, so the alpha in our paper is the alpha_sqrt from the
    # Gaussian diffusion in Ho et al.
    alphas = np.sqrt(alphas)
    return alphas


def get_distance(pos, edge_index):
    return (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=-1)


def to_torch_const(x):
    x = torch.from_numpy(x).float()
    x = nn.Parameter(x, requires_grad=False)
    return x


def center_pos(protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein'):
    if mode == 'none':
        offset = 0.
        pass
    elif mode == 'protein':
        offset = scatter_mean(protein_pos, batch_protein, dim=0)
        protein_pos = protein_pos - offset[batch_protein]
        ligand_pos = ligand_pos - offset[batch_ligand]
    else:
        raise NotImplementedError
    return protein_pos, ligand_pos, offset


# %% categorical diffusion related
def index_to_log_onehot(x, num_classes):
    assert x.max().item() < num_classes, f'Error: {x.max().item()} >= {num_classes}'
    x_onehot = F.one_hot(x, num_classes)
    # permute_order = (0, -1) + tuple(range(1, len(x.size())))
    # x_onehot = x_onehot.permute(permute_order)
    log_x = torch.log(x_onehot.float().clamp(min=1e-30))
    return log_x


def log_onehot_to_index(log_x):
    return log_x.argmax(1)


def categorical_kl(log_prob1, log_prob2):
    kl = (log_prob1.exp() * (log_prob1 - log_prob2)).sum(dim=1)
    return kl


def log_categorical(log_x_start, log_prob):
    return (log_x_start.exp() * log_prob).sum(dim=1)


def normal_kl(mean1, logvar1, mean2, logvar2):
    """
    KL divergence between normal distributions parameterized by mean and log-variance.
    """
    kl = 0.5 * (-1.0 + logvar2 - logvar1 + torch.exp(logvar1 - logvar2) + (mean1 - mean2) ** 2 * torch.exp(-logvar2))
    return kl.sum(-1)


def log_normal(values, means, log_scales):
    var = torch.exp(log_scales * 2)
    log_prob = -((values - means) ** 2) / (2 * var) - log_scales - np.log(np.sqrt(2 * np.pi))
    return log_prob.sum(-1)


def log_sample_categorical(logits):
    uniform = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
    sample_index = (gumbel_noise + logits).argmax(dim=-1)
    # sample_onehot = F.one_hot(sample, self.num_classes)
    # log_sample = index_to_log_onehot(sample, self.num_classes)
    return sample_index


def log_1_min_a(a):
    return np.log(1 - np.exp(a) + 1e-40)


def log_add_exp(a, b):
    maximum = torch.max(a, b)
    return maximum + torch.log(torch.exp(a - maximum) + torch.exp(b - maximum))


# %%


# Time embedding
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

# Local protein-ligand interaction fusion block.
class CrossInteractionBlock(nn.Module):
    def __init__(self, hidden_dim, num_r_gaussian, r_max, cross_k=16, act_fn='silu', norm=False, use_gate=True):
        super().__init__()
        self.cross_k = cross_k
        self.use_gate = use_gate
        self.dist_exp = GaussianSmearing(start=0.0, stop=r_max, num_gaussians=num_r_gaussian)

        self.score_mlp = MLP(
            in_dim=2 * hidden_dim + num_r_gaussian,
            out_dim=1,
            hidden_dim=hidden_dim,
            num_layer=2,
            norm=norm,
            act_fn=act_fn,
            act_last=False,
        )

        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.ctx_proj = nn.Linear(hidden_dim, hidden_dim)

        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, h_lig, x_lig, batch_lig, h_prot, x_prot, batch_prot):
        fused_per_graph = []
        num_graphs = int(batch_lig.max().item()) + 1

        for g in range(num_graphs):
            lig_mask = (batch_lig == g)
            pro_mask = (batch_prot == g)

            hL = h_lig[lig_mask]      # [nL, H]
            xL = x_lig[lig_mask]      # [nL, 3]
            hP = h_prot[pro_mask]     # [nP, H]
            xP = x_prot[pro_mask]     # [nP, 3]

            if hP.size(0) == 0:
                fused_per_graph.append(hL)
                continue

            k = min(self.cross_k, hP.size(0))
            dist = torch.cdist(xL, xP)                      # [nL, nP]
            knn_dist, knn_idx = torch.topk(dist, k=k, dim=1, largest=False)

            hP_sel = hP[knn_idx]                            # [nL, k, H]
            hL_rep = hL.unsqueeze(1).expand(-1, k, -1)     # [nL, k, H]

            d_feat = self.dist_exp(knn_dist.reshape(-1))    # [nL*k, R]
            d_feat = d_feat.view(hL.size(0), k, -1)         # [nL, k, R]

            attn_in = torch.cat([hL_rep, hP_sel, d_feat], dim=-1)   # [nL, k, 2H+R]
            score = self.score_mlp(attn_in.reshape(-1, attn_in.size(-1)))
            score = score.view(hL.size(0), k)               # [nL, k]

            alpha = torch.softmax(score, dim=1)             # [nL, k]
            context = torch.sum(alpha.unsqueeze(-1) * self.value_proj(hP_sel), dim=1)  # [nL, H]

            # gate = self.gate_mlp(torch.cat([hL, context], dim=-1))   # [nL, H]
            # fused = hL + gate * self.ctx_proj(context)      # [nL, H]

            if self.use_gate:
                gate = self.gate_mlp(torch.cat([hL, context], dim=-1))
                fused = hL + gate * self.ctx_proj(context)
            else:
                fused = hL + self.ctx_proj(context)
            
            fused_per_graph.append(fused)

        return torch.cat(fused_per_graph, dim=0)
# End of local interaction fusion block.

    
class GlobalPocketFusionBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.ctx_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h_lig, batch_lig, h_prot, batch_prot):
        # protein graph-level context
        z_prot = scatter(h_prot, index=batch_prot, dim=0, reduce='sum')   # [B, H]
        ctx = self.ctx_proj(z_prot)                                        # [B, H]
        ctx_lig = ctx[batch_lig]                                           # [N_lig, H]

        fused = h_lig + ctx_lig
        return fused
    
    
class LigandChannelAttention(nn.Module):
    def __init__(self, hidden_dim, reduction=4, residual=True):
        super().__init__()
        self.residual = residual
        attn_dim = max(hidden_dim // reduction, 8)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            ShiftedSoftplus(),
            nn.Linear(attn_dim, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, h_lig, batch_lig):
        """
        h_lig:     [N_ligand, H]
        batch_lig: [N_ligand]
        """
        # squeeze: graph-level channel descriptor
        z = scatter_mean(h_lig, index=batch_lig, dim=0)   # [B, H]

        # excitation: channel weights
        a = self.mlp(z)                                   # [B, H]
        a = a[batch_lig]                                  # [N_ligand, H]

        if self.residual:
            # residual channel recalibration
            h_out = (1.0 + a) * h_lig
        else:
            h_out = a * h_lig

        return h_out
    
class MultiScaleCrossInteractionBlock(nn.Module):
    def __init__(
        self,
        hidden_dim,
        num_r_gaussian,
        r_max,
        cross_k_list=(8, 16, 32),
        act_fn='silu',
        norm=False,
        use_gate=True,
        fusion_mode='concat'
    ):
        super().__init__()
        assert fusion_mode in ['concat', 'mean']
        self.cross_k_list = list(cross_k_list)
        self.fusion_mode = fusion_mode
        self.hidden_dim = hidden_dim

        self.blocks = nn.ModuleList([
            CrossInteractionBlock(
                hidden_dim=hidden_dim,
                num_r_gaussian=num_r_gaussian,
                r_max=r_max,
                cross_k=k,
                act_fn=act_fn,
                norm=norm,
                use_gate=use_gate,
            )
            for k in self.cross_k_list
        ])

        if self.fusion_mode == 'concat':
            self.fuse = nn.Sequential(
                nn.Linear(len(self.cross_k_list) * hidden_dim, hidden_dim),
                ShiftedSoftplus(),
                nn.Linear(hidden_dim, hidden_dim),
            )

    def forward(self, h_lig, x_lig, batch_lig, h_prot, x_prot, batch_prot):
        multi_scale_feats = []
        for block in self.blocks:
            h_scale = block(
                h_lig=h_lig,
                x_lig=x_lig,
                batch_lig=batch_lig,
                h_prot=h_prot,
                x_prot=x_prot,
                batch_prot=batch_prot,
            )
            multi_scale_feats.append(h_scale)

        if self.fusion_mode == 'concat':
            h_out = torch.cat(multi_scale_feats, dim=-1)   # [N_lig, S*H]
            h_out = self.fuse(h_out)                       # [N_lig, H]
        elif self.fusion_mode == 'mean':
            h_out = torch.stack(multi_scale_feats, dim=0).mean(dim=0)  # [N_lig, H]
        else:
            raise ValueError(self.fusion_mode)

        return h_out

# Model
class LIGuideNet3D(nn.Module):

    def __init__(self, config, protein_atom_feature_dim, ligand_atom_feature_dim):
        super().__init__()
        self.config = config

        # variance schedule
        self.model_mean_type = config.model_mean_type  # ['noise', 'C0']
        self.loss_v_weight = config.loss_v_weight
        # self.v_mode = config.v_mode
        # assert self.v_mode == 'categorical'
        # self.v_net_type = getattr(config, 'v_net_type', 'mlp')
        # self.bond_loss = getattr(config, 'bond_loss', False)
        # self.bond_net_type = getattr(config, 'bond_net_type', 'pre_att')
        # self.loss_bond_weight = getattr(config, 'loss_bond_weight', 0.)
        # self.loss_non_bond_weight = getattr(config, 'loss_non_bond_weight', 0.)

        self.sample_time_method = config.sample_time_method  # ['importance', 'symmetric']
        # self.loss_pos_type = config.loss_pos_type  # ['mse', 'kl']
        # print(f'Loss pos mode {self.loss_pos_type} applied!')
        # print(f'Loss bond net type: {self.bond_net_type} '
        #       f'bond weight: {self.loss_bond_weight} non bond weight: {self.loss_non_bond_weight}')

        if config.beta_schedule == 'cosine':
            alphas = cosine_beta_schedule(config.num_diffusion_timesteps, config.pos_beta_s) ** 2
            # print('cosine pos alpha schedule applied!')
            betas = 1. - alphas
        else:
            betas = get_beta_schedule(
                beta_schedule=config.beta_schedule,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                num_diffusion_timesteps=config.num_diffusion_timesteps,
            )
            alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        self.betas = to_torch_const(betas)
        self.num_timesteps = self.betas.size(0)
        self.alphas_cumprod = to_torch_const(alphas_cumprod)
        self.alphas_cumprod_prev = to_torch_const(alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = to_torch_const(np.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod = to_torch_const(np.sqrt(1. - alphas_cumprod))
        self.sqrt_recip_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod))
        self.sqrt_recipm1_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.posterior_mean_c0_coef = to_torch_const(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.posterior_mean_ct_coef = to_torch_const(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))
        # log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.posterior_var = to_torch_const(posterior_variance)
        self.posterior_logvar = to_torch_const(np.log(np.append(self.posterior_var[1], self.posterior_var[1:])))

        # atom type diffusion schedule in log space
        if config.v_beta_schedule == 'cosine':
            alphas_v = cosine_beta_schedule(self.num_timesteps, config.v_beta_s)
            # print('cosine v alpha schedule applied!')
        else:
            raise NotImplementedError
        log_alphas_v = np.log(alphas_v)
        log_alphas_cumprod_v = np.cumsum(log_alphas_v)
        self.log_alphas_v = to_torch_const(log_alphas_v)
        self.log_one_minus_alphas_v = to_torch_const(log_1_min_a(log_alphas_v))
        self.log_alphas_cumprod_v = to_torch_const(log_alphas_cumprod_v)
        self.log_one_minus_alphas_cumprod_v = to_torch_const(log_1_min_a(log_alphas_cumprod_v))

        self.register_buffer('Lt_history', torch.zeros(self.num_timesteps))
        self.register_buffer('Lt_count', torch.zeros(self.num_timesteps))

        # model definition
        self.hidden_dim = config.hidden_dim
        self.num_classes = ligand_atom_feature_dim
        if self.config.node_indicator:
            emb_dim = self.hidden_dim - 1
        else:
            emb_dim = self.hidden_dim

        # atom embedding
        self.protein_atom_emb = nn.Linear(protein_atom_feature_dim, emb_dim)

        # center pos
        self.center_pos_mode = config.center_pos_mode  # ['none', 'protein']

        # time embedding
        self.time_emb_dim = config.time_emb_dim
        self.time_emb_mode = config.time_emb_mode  # ['simple', 'sin']
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + 1, emb_dim)
            elif self.time_emb_mode == 'sin':
                self.time_emb = nn.Sequential(
                    SinusoidalPosEmb(self.time_emb_dim),
                    nn.Linear(self.time_emb_dim, self.time_emb_dim * 4),
                    nn.GELU(),
                    nn.Linear(self.time_emb_dim * 4, self.time_emb_dim)
                )
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + self.time_emb_dim, emb_dim)
            else:
                raise NotImplementedError
        else:
            self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim, emb_dim)

        # self.refine_net_type = config.model_type
        # self.refine_net = get_refine_net(self.refine_net_type, config)
        self.refine_net_type = config.model_type
        self.guide_arch = config.get("guide_arch", "single_graph")
        assert self.guide_arch in ["single_graph", "dual_branch_interaction","dual_branch_global"]

        self.cross_k = config.get("cross_k", 16)
        self.use_gate = config.get("use_gate", True)
        
        # channel attention options
        self.channel_attn_mode = config.get("channel_attn_mode", "none")
        assert self.channel_attn_mode in ["none", "se"]

        self.channel_attn_scope = config.get("channel_attn_scope", "interaction_only")
        assert self.channel_attn_scope in ["interaction_only", "global_only", "both"]

        self.channel_attn_reduction = config.get("channel_attn_reduction", 4)
        self.channel_attn_residual = config.get("channel_attn_residual", True)
        
        # multi-scale local interaction options
        self.multi_scale_interaction = config.get("multi_scale_interaction", False)
        self.cross_k_list = config.get("cross_k_list", [8, 16, 32])
        self.multi_scale_fusion = config.get("multi_scale_fusion", "concat")
        assert self.multi_scale_fusion in ["concat", "mean"]
#         if self.guide_arch == "single_graph":
#             self.refine_net = get_refine_net(self.refine_net_type, config)

#         elif self.guide_arch == "dual_branch_interaction":
#             self.protein_refine_net = get_refine_net(self.refine_net_type, config)
#             self.ligand_refine_net = get_refine_net(self.refine_net_type, config)

#             self.cross_interaction = CrossInteractionBlock(
#                 hidden_dim=self.hidden_dim,
#                 num_r_gaussian=config.num_r_gaussian,
#                 r_max=config.r_max,
#                 cross_k=self.cross_k,
#                 act_fn=getattr(config, "act_fn", "silu"),
#                 norm=getattr(config, "norm", False),
#             )
        if self.guide_arch == "single_graph":
            self.refine_net = get_refine_net(self.refine_net_type, config)

        elif self.guide_arch in ["dual_branch_interaction", "dual_branch_global"]:
            self.protein_refine_net = get_refine_net(self.refine_net_type, config)
            self.ligand_refine_net = get_refine_net(self.refine_net_type, config)

            if self.guide_arch == "dual_branch_interaction":
                if self.multi_scale_interaction:
                    self.cross_interaction = MultiScaleCrossInteractionBlock(
                        hidden_dim=self.hidden_dim,
                        num_r_gaussian=config.num_r_gaussian,
                        r_max=config.r_max,
                        cross_k_list=self.cross_k_list,
                        act_fn=getattr(config, "act_fn", "silu"),
                        norm=getattr(config, "norm", False),
                        use_gate=self.use_gate,
                        fusion_mode=self.multi_scale_fusion,
                    )
                else:
                    self.cross_interaction = CrossInteractionBlock(
                        hidden_dim=self.hidden_dim,
                        num_r_gaussian=config.num_r_gaussian,
                        r_max=config.r_max,
                        cross_k=self.cross_k,
                        act_fn=getattr(config, "act_fn", "silu"),
                        norm=getattr(config, "norm", False),
                        use_gate=self.use_gate,
                    )

            elif self.guide_arch == "dual_branch_global":
                self.global_fusion = GlobalPocketFusionBlock(
                    hidden_dim=self.hidden_dim
                )
        # channel attention for dual-branch variants
            if self.channel_attn_mode == "se":
                self.channel_attention = LigandChannelAttention(
                    hidden_dim=self.hidden_dim,
                    reduction=self.channel_attn_reduction,
                    residual=self.channel_attn_residual,
                )
        self.dock_inference = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(self.hidden_dim, 1),
        )

        # TODO: show warning if drop_protein_in_guide not in config
        self.drop_protein_in_guide = config.get("drop_protein_in_guide", False)
        assert isinstance(self.drop_protein_in_guide, bool), f"`drop_protein_in_guide` should be True or False. Got: {self.drop_protein_in_guide}"

        # TODO: show warning if maximize_property not in config
        self.maximize_property = config.get("maximize_property", False)
        assert isinstance(self.maximize_property, bool), f"`maximize_property` should be True or False. Got: {self.maximize_property}"

        self.problem_type = config.get("problem_type", "regression")
        assert self.problem_type in ["regression", "classification"], f"`problem_type` should be 'regression' or 'classification'. Got: {self.problem_type}"
        

#     # def forward(self, protein_pos, protein_atom_feature, ligand_pos, ligand_atom_feature, batch_protein, batch_ligand,
#                 time_step, return_all=False, fix_x=False):
#         batch_size = batch_protein.max().item() + 1
#         # time embedding
#         ## added to inform the model about the extent of noise that has been added
#         if self.time_emb_dim > 0:
#             if self.time_emb_mode == 'simple':
#                 input_ligand_feat = torch.cat([
#                     ligand_atom_feature,
#                     (time_step / self.num_timesteps)[batch_ligand].unsqueeze(-1)
#                 ], -1)
#             elif self.time_emb_mode == 'sin':
#                 time_feat = self.time_emb(time_step)
#                 time_feat = time_feat[batch_ligand]
#                 input_ligand_feat = torch.cat([ligand_atom_feature, time_feat], -1)
#             else:
#                 raise NotImplementedError
#         else:
#             input_ligand_feat = ligand_atom_feature

#         init_ligand_h = self.ligand_atom_emb(input_ligand_feat)
#         if self.config.node_indicator:
#             init_ligand_h = torch.cat([init_ligand_h, torch.ones(len(init_ligand_h), 1).to(init_ligand_h.device)], -1)
        
#         if self.drop_protein_in_guide is True:
#             h_all, pos_all, batch_all = init_ligand_h, ligand_pos, batch_ligand
#             # TODO: check `mask_ligand`
#             mask_ligand = torch.ones([batch_ligand.size(0)], device=batch_ligand.device).bool()
#         else:
#             h_protein = self.protein_atom_emb(protein_atom_feature)
            
#             if self.config.node_indicator:
#                 h_protein = torch.cat([h_protein, torch.zeros(len(h_protein), 1).to(h_protein.device)], -1)

#             h_all, pos_all, batch_all, mask_ligand = compose_context(
#                 h_protein=h_protein,
#                 h_ligand=init_ligand_h,
#                 pos_protein=protein_pos,
#                 pos_ligand=ligand_pos,
#                 batch_protein=batch_protein,
#                 batch_ligand=batch_ligand,
#             )
#         ## get the hidden states from GNN
#         outputs = self.refine_net(h_all, pos_all, mask_ligand, batch_all, return_all=return_all, fix_x=fix_x)
#         if fix_x:
#             assert torch.all(torch.eq(outputs['x'], pos_all))
#         ## aggregate/pool the hidden states
#         aggregate_output = scatter(outputs['h'], index=batch_all, dim=0, reduce='sum')
#         ## get the binding energy
#         output = self.dock_inference(aggregate_output) 
#         return output
    def forward(self, protein_pos, protein_atom_feature, ligand_pos, ligand_atom_feature,
                batch_protein, batch_ligand, time_step, return_all=False, fix_x=False):

        batch_size = batch_protein.max().item() + 1

        # ---- ligand time embedding ----
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                input_ligand_feat = torch.cat([
                    ligand_atom_feature,
                    (time_step / self.num_timesteps)[batch_ligand].unsqueeze(-1)
                ], -1)
            elif self.time_emb_mode == 'sin':
                time_feat = self.time_emb(time_step)
                time_feat = time_feat[batch_ligand]
                input_ligand_feat = torch.cat([ligand_atom_feature, time_feat], -1)
            else:
                raise NotImplementedError
        else:
            input_ligand_feat = ligand_atom_feature

        init_ligand_h = self.ligand_atom_emb(input_ligand_feat)
        if self.config.node_indicator:
            init_ligand_h = torch.cat(
                [init_ligand_h, torch.ones(len(init_ligand_h), 1, device=init_ligand_h.device)], dim=-1
            )

        # ---- baseline single-graph guidance path ----
        if self.guide_arch == "single_graph":
            if self.drop_protein_in_guide is True:
                h_all, pos_all, batch_all = init_ligand_h, ligand_pos, batch_ligand
                mask_ligand = torch.ones([batch_ligand.size(0)], device=batch_ligand.device).bool()
            else:
                h_protein = self.protein_atom_emb(protein_atom_feature)
                if self.config.node_indicator:
                    h_protein = torch.cat(
                        [h_protein, torch.zeros(len(h_protein), 1, device=h_protein.device)], dim=-1
                    )

                h_all, pos_all, batch_all, mask_ligand = compose_context(
                    h_protein=h_protein,
                    h_ligand=init_ligand_h,
                    pos_protein=protein_pos,
                    pos_ligand=ligand_pos,
                    batch_protein=batch_protein,
                    batch_ligand=batch_ligand,
                )

            outputs = self.refine_net(h_all, pos_all, mask_ligand, batch_all,
                                      return_all=return_all, fix_x=fix_x)
            if fix_x:
                assert torch.all(torch.eq(outputs['x'], pos_all))

            aggregate_output = scatter(outputs['h'], index=batch_all, dim=0, reduce='sum')
            output = self.dock_inference(aggregate_output)
            return output

        # ---- new path: dual-branch interaction fusion ----
        # elif self.guide_arch == "dual_branch_interaction":
#             assert self.drop_protein_in_guide is False, \
#                 "dual_branch_interaction requires protein information."

#             h_protein = self.protein_atom_emb(protein_atom_feature)
#             if self.config.node_indicator:
#                 h_protein = torch.cat(
#                     [h_protein, torch.zeros(len(h_protein), 1, device=h_protein.device)], dim=-1
#                 )

#             protein_mask = torch.zeros(h_protein.size(0), device=h_protein.device).bool()
#             ligand_mask = torch.ones(init_ligand_h.size(0), device=init_ligand_h.device).bool()

#             prot_outputs = self.protein_refine_net(
#                 h_protein, protein_pos, protein_mask, batch_protein,
#                 return_all=return_all, fix_x=True
#             )
#             lig_outputs = self.ligand_refine_net(
#                 init_ligand_h, ligand_pos, ligand_mask, batch_ligand,
#                 return_all=return_all, fix_x=True
#             )

#             hP = prot_outputs['h']     # [N_protein, H]
#             hL = lig_outputs['h']      # [N_ligand, H]

#             fused_hL = self.cross_interaction(
#                 h_lig=hL,
#                 x_lig=ligand_pos,
#                 batch_lig=batch_ligand,
#                 h_prot=hP,
#                 x_prot=protein_pos,
#                 batch_prot=batch_protein,
#             )

#             aggregate_output = scatter(fused_hL, index=batch_ligand, dim=0, reduce='sum')
#             output = self.dock_inference(aggregate_output)
#             return output
        elif self.guide_arch in ["dual_branch_interaction", "dual_branch_global"]:
            assert self.drop_protein_in_guide is False, \
                f"{self.guide_arch} requires protein information."

            h_protein = self.protein_atom_emb(protein_atom_feature)
            if self.config.node_indicator:
                h_protein = torch.cat(
                    [h_protein, torch.zeros(len(h_protein), 1, device=h_protein.device)], dim=-1
                )

            protein_mask = torch.zeros(h_protein.size(0), device=h_protein.device).bool()
            ligand_mask = torch.ones(init_ligand_h.size(0), device=init_ligand_h.device).bool()

            prot_outputs = self.protein_refine_net(
                h_protein, protein_pos, protein_mask, batch_protein,
                return_all=return_all, fix_x=True
            )
            lig_outputs = self.ligand_refine_net(
                init_ligand_h, ligand_pos, ligand_mask, batch_ligand,
                return_all=return_all, fix_x=True
            )

            hP = prot_outputs['h']     # [N_protein, H]
            hL = lig_outputs['h']      # [N_ligand, H]

            if self.guide_arch == "dual_branch_interaction":
                fused_hL = self.cross_interaction(
                    h_lig=hL,
                    x_lig=ligand_pos,
                    batch_lig=batch_ligand,
                    h_prot=hP,
                    x_prot=protein_pos,
                    batch_prot=batch_protein,
                )
                if self.channel_attn_mode == "se" and self.channel_attn_scope in ["interaction_only", "both"]:
                    fused_hL = self.channel_attention(fused_hL, batch_ligand)

            elif self.guide_arch == "dual_branch_global":
                fused_hL = self.global_fusion(
                    h_lig=hL,
                    batch_lig=batch_ligand,
                    h_prot=hP,
                    batch_prot=batch_protein,
                )
                if self.channel_attn_mode == "se" and self.channel_attn_scope in ["global_only", "both"]:
                    fused_hL = self.channel_attention(fused_hL, batch_ligand)


            aggregate_output = scatter(fused_hL, index=batch_ligand, dim=0, reduce='sum')
            output = self.dock_inference(aggregate_output)
            return output            
    # atom type diffusion process
    def q_v_pred_one_timestep(self, log_vt_1, t, batch):
        # q(vt | vt-1)
        log_alpha_t = extract(self.log_alphas_v, t, batch)
        log_1_min_alpha_t = extract(self.log_one_minus_alphas_v, t, batch)

        # alpha_t * vt + (1 - alpha_t) 1 / K
        log_probs = log_add_exp(
            log_vt_1 + log_alpha_t,
            log_1_min_alpha_t - np.log(self.num_classes)
        )
        return log_probs

    def q_v_pred(self, log_v0, t, batch):
        # compute q(vt | v0)
        log_cumprod_alpha_t = extract(self.log_alphas_cumprod_v, t, batch)
        log_1_min_cumprod_alpha = extract(self.log_one_minus_alphas_cumprod_v, t, batch)

        log_probs = log_add_exp(
            log_v0 + log_cumprod_alpha_t,
            log_1_min_cumprod_alpha - np.log(self.num_classes)
        )
        return log_probs

    def q_v_sample(self, log_v0, t, batch):
        log_qvt_v0 = self.q_v_pred(log_v0, t, batch)
        sample_index = log_sample_categorical(log_qvt_v0)
        log_sample = index_to_log_onehot(sample_index, self.num_classes)
        return sample_index, log_sample

    def _predict_x0_from_eps(self, xt, eps, t, batch):
        pos0_from_e = extract(self.sqrt_recip_alphas_cumprod, t, batch) * xt - \
                      extract(self.sqrt_recipm1_alphas_cumprod, t, batch) * eps
        return pos0_from_e

    def q_pos_posterior(self, x0, xt, t, batch):
        # Compute the mean and variance of the diffusion posterior q(x_{t-1} | x_t, x_0)
        pos_model_mean = extract(self.posterior_mean_c0_coef, t, batch) * x0 + \
                         extract(self.posterior_mean_ct_coef, t, batch) * xt
        return pos_model_mean


    def sample_time(self, num_graphs, device, method):
        if method == 'importance':
            if not (self.Lt_count > 10).all():
                return self.sample_time(num_graphs, device, method='symmetric')

            Lt_sqrt = torch.sqrt(self.Lt_history + 1e-10) + 0.0001
            Lt_sqrt[0] = Lt_sqrt[1]  # Overwrite decoder term with L1.
            pt_all = Lt_sqrt / Lt_sqrt.sum()

            time_step = torch.multinomial(pt_all, num_samples=num_graphs, replacement=True)
            pt = pt_all.gather(dim=0, index=time_step)
            return time_step, pt

        elif method == 'symmetric':
            time_step = torch.randint(
                0, self.num_timesteps, size=(num_graphs // 2 + 1,), device=device)
            time_step = torch.cat(
                [time_step, self.num_timesteps - time_step - 1], dim=0)[:num_graphs]
            pt = torch.ones_like(time_step).float() / self.num_timesteps
            return time_step, pt

        else:
            raise ValueError

    def get_loss(
            self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, dock, time_step=None, return_pred=False
    ):
        num_graphs = batch_protein.max().item() + 1
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode=self.center_pos_mode)

        # 1. sample noise levels
        if time_step is None:
            time_step, pt = self.sample_time(num_graphs, protein_pos.device, self.sample_time_method)
        else:
            pt = torch.ones_like(time_step).float() / self.num_timesteps
        ## precomputed beforehand to save computational time. Here it is only indexed based on the time_step
        a = self.alphas_cumprod.index_select(0, time_step)  # (num_graphs, )

        # 2. perturb pos and v
        a_pos = a[batch_ligand].unsqueeze(-1)  # (num_ligand_atoms, 1)
        ## sampling a normal distribution to add as noise
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        ## update the coordinates
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise  # pos_noise * std
        ## update the categories
        # Vt = a * V0 + (1-a) / K
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ## move some of the probablity mass to other indexes
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        # 3. forward-pass NN, feed perturbed pos and v, output noise
        preds = self(
            protein_pos=protein_pos,
            protein_atom_feature=protein_v,
            batch_protein=batch_protein,

            ligand_pos=ligand_pos_perturbed,
            ligand_atom_feature=F.one_hot(ligand_v_perturbed, self.num_classes),
            batch_ligand=batch_ligand,
            time_step=time_step,
            fix_x=True
        )

        if self.problem_type == "regression":
            loss_func = nn.MSELoss()
            loss = loss_func(preds.view(-1), dock)
        elif self.problem_type == "classification":
            loss_func = nn.BCEWithLogitsLoss()
            loss = loss_func(preds.view(-1), dock.float())
        else:
            raise ValueError(f"Unknown problem type: {self.problem_type}")
        if return_pred:
            return loss, preds
        else:
            return loss

    def get_gradients_guide(self, protein_pos, protein_atom_feature, ligand_pos, ligand_atom_feature, batch_protein, batch_ligand, time_step, pos_only=False, clamp_pred_min=None, clamp_pred_max=None):
        ## get the gradients w.r.t ligand position and features using the Binding-affinity EGNN predictor
        self.eval()
        self.zero_grad()
        with torch.enable_grad(): ## needed during inference
            ligand_pos = ligand_pos.detach().requires_grad_(True)
            if not pos_only:
                ligand_atom_feature = ligand_atom_feature.detach().requires_grad_(True)
            pred = self(
                protein_pos=protein_pos,
                protein_atom_feature=protein_atom_feature.float(),
                ligand_pos=ligand_pos,
                ligand_atom_feature=ligand_atom_feature.float(),
                batch_protein=batch_protein,
                batch_ligand=batch_ligand,
                time_step=time_step,
                fix_x=True
            )
            if self.problem_type not in ("classification", ):
                if clamp_pred_min is not None or clamp_pred_max is not None:
                    pred = torch.clamp(pred, min=clamp_pred_min, max=clamp_pred_max)
            else:
                raise NotImplementedError(f"Not implemented for {self.problem_type} problem type")
            if self.maximize_property:
                # maximize pred => minimize -pred`
                pred = -pred
            # pred.mean().backward()
            ## must reduce the binding energies (Vina Dock) - take the mean of pred across the batch 
            ## "ligand_pos_grad" is in increasing direction
            ## must subtract it at the end
            ligand_pos_grad = torch.autograd.grad(pred.sum(), ligand_pos, retain_graph=True)[0]  
            if not pos_only:
                ligand_atom_feature_grad = torch.autograd.grad(pred.sum(), ligand_atom_feature, retain_graph=True)[0]
                return ligand_pos_grad, ligand_atom_feature_grad
            return ligand_pos_grad
    

def extract(coef, t, batch):
    out = coef[t][batch]
    return out.unsqueeze(-1)
