import torch
import torch.nn as nn

class PUloss(nn.Module):

    def __init__(self, prior):
        super(PUloss, self).__init__()
        self.prior = prior
        self.loss = lambda x: torch.sigmoid(-x)

    def forward(self, z, pos_idx, unl_idx):
        # print(f'z.shape: {z.shape}')
        z = z.squeeze(-1)
        # print(f'z.shape: {z.shape}')
        batch_size = z.size(0)
        pu_loss = torch.zeros(batch_size, device=z.device)

        if pos_idx.any():
            pos_logit = z[pos_idx]
            # print(f'pos_logit.shape: {pos_logit.shape}')
            pos_loss = self.prior * (self.loss(pos_logit) - self.loss(-pos_logit))
            # print(f'pos_loss.shape: {pos_loss.shape}')
            # print(f'pu_loss.shape: {pu_loss.shape}')
            pu_loss[pos_idx] = pos_loss        
        
        if unl_idx.any():
            unl_logit = z[unl_idx]
            unl_loss = self.loss(-unl_logit)
            pu_loss[unl_idx] = unl_loss

        return pu_loss

# class PUloss(nn.Module):

#     def __init__(self, prior):
#         super(PUloss, self).__init__()
#         self.prior = prior
#         self.loss = lambda x: torch.sigmoid(-x)

#     def forward(self, z_p_tr, z_u_tr):
#         N_p = z_p_tr.size(0)
#         N_u = z_u_tr.size(0)
        
#         loss_p = self.loss(z_p_tr)
#         loss_u = self.loss(-z_u_tr)
#         loss_p_inv = self.loss(-z_p_tr)
              
#         pos_risk = self.prior * torch.sum(loss_p) / N_p
#         neg_risk = torch.sum(loss_u) / N_u - self.prior * torch.sum(loss_p_inv) / N_p
#         risk = pos_risk + torch.clamp(neg_risk, min=0)
#         return risk



 