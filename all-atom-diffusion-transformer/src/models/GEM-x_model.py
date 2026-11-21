
import torch
import torch.nn as nn
import sys


def modulate( x, scale, shift):
        # x: (batch, seq, dim), scale/shift: (batch, dim)
        scale = scale.unsqueeze(1)  # → (batch, 1, dim)
        shift = shift.unsqueeze(1)  # → (batch, 1, dim)
        return x * (1 + scale) + shift



class HybridBlock(nn.Module):
    def __init__(self,d_model, nhead,d_state,mlp_ratio,mlp_drop=0.0):
        super().__init__()
        # Let Transformer know inputs are (batch, seq, dim)
        self.tf = nn.MultiheadAttention( embed_dim=d_model,num_heads=nhead,bias=True,batch_first=True )
        #self.tf=nn.Sequential(nn.Linear(d_model, d_state), nn.SiLU(),nn.Linear(d_state, d_model))
        #self.mm = nn.Sequential(nn.Linear(d_model, d_state), nn.SiLU(),nn.Linear(d_state, d_model))
        
        self.projector=nn.Linear(d_model,2*d_model)
        self.mm= nn.MultiheadAttention( embed_dim=2*d_model,num_heads=nhead,bias=True,batch_first=True )
        self.return_proj=nn.Linear(2*d_model,d_model)
        
        self.adalnmm = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 3*d_model))
        self.adalntf = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 3*d_model))
        self.adalnmlp = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 3*d_model))


        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.hidden=int(mlp_ratio*d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, self.hidden),
            nn.SiLU(),
            nn.Dropout(mlp_drop),
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden,d_model),
            nn.Dropout(mlp_drop)
        )




    def forward(self, x, c,mask):
        #shiftmsa, scalemsa, gatemsa,shiftmma,scalemma,gatemma,shiftmlp,scalemlp,gatemlp = self.adaln(c).chunk(9, dim=-1)
        # ---- Block 1: Transformer FiLM ----

        #_x = modulate(self.norm(x), scalemsa, shiftmsa)
        shiftmsa,scalemsa,gatemsa= self.adalntf(c).chunk(3, dim=-1)
        shiftmma,scalemma,gatemma= self.adalnmm(c).chunk(3, dim=-1)
        shiftmlp,scalemlp,gatemlp= self.adalnmlp(c).chunk(3, dim=-1)
        _x = modulate(self.norm(x), scalemsa, shiftmsa)
        
 
        tfo = self.tf(_x,_x,_x,key_padding_mask=mask, need_weights=False)[0]
        keep = (~mask).unsqueeze(-1)          # True/1 where valid
        tfo = torch.where(keep, tfo, torch.zeros_like(tfo))  # → (batch, seq_len, 6)
        tfo = torch.nan_to_num(tfo, nan=0.0, posinf=0.0, neginf=0.0)
        x = x + gatemsa.unsqueeze(1) * tfo

       

        _x = modulate(self.norm(x), scalemma, shiftmma)
       
        _x=self.projector(_x)
        mmo=self.mm(_x,_x,_x,key_padding_mask=mask, need_weights=False)[0]
        mmo=self.return_proj(mmo)
    
    
        x = x + gatemma.unsqueeze(1) * mmo

        # ---- Block 3: MLP FiLM ----
        _x = modulate(self.norm(x), scalemlp, shiftmlp)
        mlp_out = self.mlp(_x)                        # → (batch, seq_len, 6)
        x = x + gatemlp.unsqueeze(1) * mlp_out

        return x




class PropertyEmbedder(nn.Module):
    """Embeds scalar properties into vector representations, with support for CFG."""

    def __init__(self, num_properties,hidden_dim,  dropout_prob=0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(num_properties, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.null_embedding = nn.Parameter(torch.zeros(hidden_dim))  # Learnable null embedding
        self.num_properties = num_properties
        self.dropout_prob = dropout_prob

    def token_drop(self, batch_size, device, force_drop_mask=None):
        """Returns a boolean mask: True means use null embedding."""
        if force_drop_mask is not None:
            drop_mask = force_drop_mask.bool()
        elif self.dropout_prob > 0:
            drop_mask = torch.rand(batch_size, device=device) < self.dropout_prob
        else:
            drop_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        return drop_mask

    def forward(self, x, train=False, force_drop_mask=None):
        batch_size = x.shape[0]
        drop_mask = self.token_drop(batch_size, x.device, force_drop_mask if (train or force_drop_mask is not None) else None)
        emb = self.mlp(x)
        emb = torch.where(
            drop_mask[:, None],
            self.null_embedding[None, :],
            emb
        )
        return emb

class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_dim, frequency_embedding_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_dim = frequency_embedding_dim

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_dim)
        t_freq=t_freq.to(t.device)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """Embeds class labels into vector representations.

    Also handles label dropout for classifier-free guidance.
    """

    def __init__(self, num_classes, hidden_dim, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_dim)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """Drops labels to enable classifier-free guidance."""
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, 0, labels)
       
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
       
        num_emb = self.embedding_table.num_embeddings
        mx = int(labels.max())
        mn = int(labels.min())
        if mx >= num_emb or mn < 0:
            raise RuntimeError(
                f"[DatasetEmbedder] labels in [{mn},{mx}] but embedding has {num_emb} rows; "
                f"num_classes={self.num_classes}, dropout_prob={self.dropout_prob}"
            )
        embeddings = self.embedding_table(labels)
        return embeddings


def get_pos_embedding(indices, emb_dim, max_len=2048):
    """Creates sine / cosine poDiTional embeddings from a prespecified indices.

    Args:
        indices: offsets of size [..., num_tokens] of type integer
        emb_dim: embedding dimension
        max_len: maximum length

    Returns:
        poDiTional embedding of shape [..., num_tokens, emb_dim]
    """
    K = torch.arange(emb_dim // 2, device=indices.device)
    pos_embedding_sin = torch.sin(
        indices[..., None] * math.pi / (max_len ** (2 * K[None] / emb_dim))
    ).to(indices.device)
    pos_embedding_cos = torch.cos(
        indices[..., None] * math.pi / (max_len ** (2 * K[None] / emb_dim))
    ).to(indices.device)
    pos_embedding = torch.cat([pos_embedding_sin, pos_embedding_cos], axis=-1)
    return pos_embedding
class FinalLayer(nn.Module):
    """The final layer of DiT."""

    def __init__(self, hidden_dim, out_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_dim, out_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), scale,shift)
        x = self.linear(x)
        return x


    




# instantiate
import math


class GMoE(nn.Module):
    def __init__(self, num_experts=16,class_dropout_prob=0.1, d_model=64, d_state=32,  nhead=4,
               top_k=8,noise_std=0.05,capacity_factor=3,load_coeff=0.5, ):
      super().__init__()
      self.experts = nn.ModuleList([HybridBlock(d_model, nhead,d_state,mlp_ratio=4,mlp_drop=0.0) for _ in range(num_experts)])
      self.num_experts = num_experts
      self.d_model=d_model
      self.load_coeff=load_coeff
      self.capacity_factor=capacity_factor
      
      #self.x_embedder = nn.Linear(2 * d_x, d_model, bias=True)
      self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model),nn.SiLU(),nn.Linear(d_model,2*d_model))
      #self.energy_embedder = EnergyEmbedder( num_energies, d_model,class_dropout_prob)
      
      self.top_k = top_k
      self.normx=nn.LayerNorm(d_model)
      #self.d_x=d_x

      self.noise_std=noise_std
      self.gate_mlp=nn.Sequential(
          nn.Linear(d_model,4*d_model),
          nn.SiLU(),
          nn.Linear(4*d_model,d_model), )
      self.gate_dim=nn.Linear(d_model,num_experts)
      
    
    def forward(self, x, c,mask,return_weights=False, ):

        
        
       

        D=self.d_model
         # (B,N,d_x) -> (B,N,d_model)
        B,N,d=x.shape

        
        
        
        if not torch.isfinite(x).all():
            print("Non-finite values in x (NaN or Inf)")

        
        #x_emb = self.x_embedder(torch.cat([x, x_sc], dim=-1)) + pos_emb
        

        #shiftmod,scalemod=self.adaln(c).chunk(2,dim=-1)
       
        gate_in=c
        
        logits=self.gate_mlp(gate_in, )
        logits=self.gate_dim(logits) 
        logits = logits.unsqueeze(1).expand(-1, N, -1) 
      
        block_mask=~mask

        if self.training:
            noise = torch.randn_like(logits) * 0.01*self.noise_std 
        else :
            noise=torch.randn_like(logits)*self.noise_std*0    # noise_std hyperparam
        logits = logits + noise
        
        probs = torch.softmax(logits, dim=-1)
        save_probs=probs.clone()
        
        top_probs, top_index = probs.topk(self.top_k, dim=-1)
        topk_mask = torch.zeros_like(probs, dtype=torch.bool)   # (B, N, E)
        topk_mask.scatter_(dim=-1, index=top_index, value=True)

        
        weights = probs * topk_mask.float()                     # (B, N, E)
        valid_tok = mask.unsqueeze(-1).float()                  # (B, N, 1)

        routed=(weights>0).float()
       
        weights = weights * valid_tok                           # zero padded tokens
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-9)

       
        routed = (weights > 0).float()
        within_capacity = torch.ones_like(weights, dtype=torch.bool)

        expert_outputs = []
        expert_weights = []
        

        for e_id,expert in enumerate(self.experts):

            mask_valid=mask
            routed_tok = (weights[..., e_id] > 0) & mask_valid          # (B, N) bool

    # If no token anywhere is routed+valid for this expert, skip
            if not routed_tok.any():
                continue

    # Keep only batch rows with at least one routed+valid token
            rows_keep = routed_tok.any(dim=1)                           # (B,)
            if not rows_keep.any():
                 continue

    # Subset tensors for rows that matter to this expert
            x_sub          = x[rows_keep]                               # (B_sub, N, D)
            block_mask_sub = block_mask[rows_keep]                      # (B_sub, N)
            routed_tok_sub = routed_tok[rows_keep]                      # (B_sub, N)
            w_sub          = weights[rows_keep, :, e_id].unsqueeze(-1)
            #w_sub = w_sub * expert_valid_sub.unsqueeze(-1).float()     # zero tokens this expert didn’t see  (B_sub, N, 1)

    # Expert-specific valid mask (Hybrid expects mask=True for valid tokens)
            expert_valid_sub = (~block_mask_sub) & routed_tok_sub       # (B_sub, N)
            expert_pad_sub   = ~expert_valid_sub 
            w_sub = w_sub * expert_valid_sub.unsqueeze(-1).float()

    # Call the expert only on these rows, with the per-expert mask
            y_sub = expert( x_sub, c[rows_keep], expert_pad_sub
    )  # (B_sub, N, D_out)

    # Hard zero tokens this expert didn’t see (defensive)
            y_sub = y_sub.masked_fill(expert_pad_sub.unsqueeze(-1), 0.0)

    # Scatter back to full batch shape
            D_out = y_sub.size(-1)
            y_e = x.new_zeros(B, N, D_out)
            w_e = x.new_zeros(B, N, 1)
            y_e[rows_keep] = y_sub
            w_e[rows_keep] = w_sub

            expert_outputs.append(y_e)   # (B, N, D_out)
            expert_weights.append(w_e)   # (B, N, 1)
            #used_e_ids.append(e_id)  

        #print(f"expert_outputs length: {len(expert_outputs)}, expert_weights length: {len(expert_weights)}")
        weight_matrix=torch.stack(expert_weights,dim=-1).permute(0,1,3,2)
        den = weight_matrix.sum(dim=2, keepdim=True).clamp_min(1e-9)
        weight_matrix = weight_matrix / den   
        

        
        #print(f"weight_matrix shape: {weight_matrix.shape}, logweights shape: {logweights.shape}")

        final_out=torch.stack(expert_outputs,dim=-1).permute(0,1,3,2)
        weighted_output= final_out*weight_matrix
        return_out=weighted_output.sum(dim=2)
         #B,N,self.num_experts,channels
        #print(f"final_out shape: {final_out.shape}")
        #final_out=final_out.sum(dim=-1
        #logstdevs=self.log_stdmlp(x, t, dataset_idx, spacegroup, property_vector,mask,property_drop_mask)
        #print(f"logstdevs before shape: {logstdevs.shape}")
        #logstdevs=self.log_std_dim(logstdevs)
        #print(f"logstdevs shape: {logstdevs.shape}")
        #logstdevs=torch.mean(logstdevs,dim=1,keepdim=True) #(B,1,1)
        routed_cap=((weights > 0) & within_capacity).float()

        valid_cnt = mask.sum().clamp_min(1)
        #P = (weights * mask.unsqueeze(-1)).sum((0,1)) / valid_cnt
        P=(probs*valid_tok).sum(dim=(0,1))/valid_cnt
        used = routed_cap.sum() + 1e-8                                             # scalar
        f = (routed_cap.sum(dim=(0, 1)) / used).detach()                           # (E,), no grad

        load_balancing_loss=self.load_coeff*self.num_experts*(f*P).sum()
        if return_weights:
            return return_out,load_balancing_loss,save_probs
        else:
        
            return return_out,load_balancing_loss
    
    
class Hybrid(nn.Module):
    def __init__(self, d_x, d_model=256, d_state=128, num_layers=12, nhead=6,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_datasets=2,  # clf-free guidance input
        num_spacegroups=230,
        num_energies=2,
        num_gaussians=8,
        num_properties=1,
        num_experts=16,
        top_k=8,
        noise_std=0.05,
        capacity_factor=3,
        load_coeff=0.5,
        ):
        
        super().__init__()
        self.d_x = d_x
        self.d_model = d_model
        self.nhead = nhead
        self.top_k=top_k
        self.num_experts=num_experts
        self.d_state=d_state
        self.noise_std=noise_std
        self.capacity_factor=capacity_factor
        self.load_coeff=load_coeff


        self.x_embedder = nn.Linear(2 * d_x, d_model, bias=True)
        self.t_embedder = TimestepEmbedder(d_model)
        #print("Dataset embedding")
        self.dataset_embedder = LabelEmbedder(num_datasets, d_model, class_dropout_prob)
        #print("Spacegroup embedding")
        self.spacegroup_embedder = LabelEmbedder(num_spacegroups, d_model, class_dropout_prob)
        #self.energy_embedder = EnergyEmbedder( num_energies, d_model,class_dropout_prob)
        self.property_embedder = PropertyEmbedder(num_properties, d_model,class_dropout_prob)

        self.blocks = nn.ModuleList(
             GMoE(num_experts=self.num_experts,class_dropout_prob=class_dropout_prob, d_model=self.d_model, d_state=self.d_state,  nhead=self.nhead,
               top_k=self.top_k,noise_std=self.noise_std,capacity_factor=self.capacity_factor,load_coeff=self.load_coeff,
        ) for _ in range(num_layers)
        )
        self.final_layer = FinalLayer(d_model, num_gaussians*d_x)
        self.logweights_dim=FinalLayer(d_model,num_gaussians)
        self.log_stdmlp=FinalLayer(d_model, 1)
        self.num_g=num_gaussians
        

        self.initialize_weights()
    def ImgtoCrystal(self,x):           # (B,C,N,1) -> (B,N,C)
        assert x.dim()==4 and x.size(-1)==1, f"got {x.shape}"
        return x.squeeze(-1).permute(0,2,1).contiguous()  


    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize label embedding table:
        nn.init.normal_(self.dataset_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.spacegroup_embedder.embedding_table.weight, std=0.02)
        #nn.init.normal_(self.energy_embedder.mlp[0].weight, std=0.02)
        #nn.init.normal_(self.energy_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.property_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.property_embedder.mlp[2].weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for moe in self.blocks:
            for expert in moe.experts:
                nn.init.constant_(expert.adalnmlp[-1].weight, 0)
                nn.init.constant_(expert.adalnmlp[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.normal_(self.final_layer.linear.weight, std=0.02)
        nn.init.normal_(self.final_layer.linear.bias, std=0.02)

    def forward(self, x, t, dataset_idx, spacegroup,property_vector, mask, x_sc=None,property_drop_mask=None,weights=False):
        """Forward pass of DiT.

        Args:
            x (torch.Tensor): Input data tensor (B, N, d_in)
            t (torch.Tensor): Time step for each sample (B,)
            dataset_idx (torch.Tensor): Dataset index for each sample (B,)
            spacegroup (torch.Tensor): Spacegroup index for each sample (B,)
            property_vector (torch.Tensor): Property vector for each sample (B, num_properties)
            energy_vector (torch.Tensor): Energy vector for each sample (B, num_energies)
            mask (torch.Tensor): True if valid token, False if padding (B, N)
            x_sc (torch.Tensor): Self-conditioning x (B, N, d_in)
        """
        # Positonal embedding
        x=self.ImgtoCrystal(x) 
        B,N,d=x.shape
        
        token_index = torch.cumsum(mask, dim=-1, dtype=torch.int64) - 1
        pos_emb = get_pos_embedding(token_index, self.d_model)
        #print(f"pos_emb inside Hybrid: {pos_emb}")
        #print(f"mask_received:{mask}")

        # Self-conditioning and input embeddings: (B, N, d)
        if x_sc is None or x_sc.shape != x.shape:
            x_sc = torch.zeros_like(x)
        #print(f"x shape in Hybrid: {x}, x_sc shape: {x_sc}, pos_emb shape: {pos_emb.shape}")
        x = self.x_embedder(torch.cat([x, x_sc], dim=-1)) + pos_emb

        # Conditioning embeddings
        t = self.t_embedder(t)  # (B, d)
        #print(f"###### Inside forward of class Hybrid ######\nPrinting dataset_idx: {dataset_idx}")
        d = self.dataset_embedder(dataset_idx, self.training)  # (B, d)
        s = self.spacegroup_embedder(spacegroup, self.training)  # (B, d)
        #e = self.energy_embedder(self.training,energy_drop_mask)
        #print(property_vector.shape) # (B, d)

       
        c = t + d + s # (B, 1, d)

        # Transformer blocks
        load=0.0
        wt_layer_list=[]
        for block in self.blocks:
            if weights:
                
                x,load_bal,weight_matrix= block(x, c, mask,return_weights=True)
                wt_layer_list.append(weight_matrix)

            x,load_bal = block(x, c, mask)
            load+=load_bal
            # (B, N, d)
        x = x * mask[..., None]
        if weights:
            wt_layer_list=torch.stack(wt_layer_list,dim=0)

        # Prediction layer

        
        
        load/=len(self.blocks)
        load_balancing_loss=load

        #print(f"logstdevs before shape: {logstdevs.shape}")
        logstdevs=self.log_stdmlp(x, c)
        #logstdevs=self.log_std_dim(logstdevs)
        logstdevs=torch.mean(logstdevs,dim=1,keepdim=True) #(B,1,1)
        logweights=self.logweights_dim(x,c)        
         # (B, N, num_gaussians)

        means = self.final_layer(x, c) 
        means=means.view(B,N,self.num_g,self.d_x)
        h=N
        w=1
        bs= means.shape[0]
        K=self.num_g
        channels=self.d_x
        means = means.reshape(bs, K, channels, h, w)
        logweights = logweights.reshape(bs, K,1,h,w).log_softmax(dim=1)
        logstdevs = logstdevs.reshape(bs, 1, 1, 1, 1)
        if weights:
            output_dict=dict(means=means,logstds=(logstdevs),logweights=logweights,load_balancing=load_balancing_loss,weight_matrix=wt_layer_list)
        else:
            output_dict=dict(means=means,logstds=(logstdevs),logweights=logweights,load_balancing=load_balancing_loss)
        """for k,v in output_dict.items():
            if isinstance(v, torch.Tensor):
                print(f"output_dict[{k}]: {v}")"""
        #print(f"output_dict keys: {output_dict.keys()}")
         # (B, N, d_x)
        
        #print(f"hybrid_out:{x}")
        return output_dict
    def forward_with_cfg(self, x, t, dataset_idx, spacegroup,property_vector, mask, x_sc=None,return_weights=False):
        """Forward pass of DiT, but also batches the unconditional forward pass for classifier-free
        guidance.

        Assumes batch x's and class labels are ordered such that the first half are the conditional
        samples and the second half are the unconditional samples.
        """
        #print(f"property_vector.shape",property_vector.shape)
        half_x = x[: len(x) // 2]
        combined_x = torch.cat([half_x, half_x], dim=0)
        B = x.shape[0] // 2  # batch size for conditional/unconditional
    # Construct force drop masks: False for conditional, True for unconditional
        force_drop_mask = torch.cat([
        torch.zeros(B, dtype=torch.bool, device=x.device),
        torch.ones(B, dtype=torch.bool, device=x.device)
    ], dim=0)
        
       
        model_out = self.forward(combined_x, t, dataset_idx, spacegroup,property_vector, mask, x_sc,property_drop_mask=force_drop_mask,weights=return_weights)
       
        
        return model_out


